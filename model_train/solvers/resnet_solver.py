# Import essential libraries
import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Import Model
#from torchvision.models import resnet50
from models.resnet_bcos import resnet18
from models.bagnet import bagnet17, bagnet9, bagnet33
from models.cam import cam_resnet50
from models.calm import calm_resnet50
from models.resnet import resnet50

# Import Logger
from tqdm import tqdm
import wandb

# Import Metrics 
from torchmetrics.classification import BinaryConfusionMatrix
from sklearn.metrics import roc_curve, roc_auc_score
from posthoc_explanations.metrics import sstt, ncc

# Explanations
from posthoc_explanations.explainers import InputGradient_explainer, IntegratedGradient_explainer, GuidedGCam_explainer, GuidedBackprop_explainer, LRP_explainer, InputXGradient_explainer
from posthoc_explanations.explainers import GCam_explainer, LayerGradientXActivation_explainer, LayerGradientShap_explainer, LayerLRP_explainer, LayerConductance_explainer, LayerActivation_explainer
from posthoc_explanations.explainers import ShapleyValues_explainer, Lime_explainer
from posthoc_explanations.explainers import gif_explainer
from posthoc_explanations.utils import visualize_image_attr
from utils.train_utils import to_numpy

# Util for explanations
from posthoc_explanations.utils import replace_relu, extract_features
from models.bcos_utils import grad_to_img

class resnet_solver(object):
    # Train and test ResNet50.
    def __init__(self, exp_configs, data_loader):
        self.exp_configs = exp_configs
        self.TRAIN_DISEASES = ["Cardiomegaly"]
        self.use_gpu = exp_configs.use_gpu
        self.use_wandb = exp_configs.use_wandb
        self.disable_tqdm = exp_configs.disable_tqdm
        self.batch_size = exp_configs.batch_size
        self.criterion = torch.nn.BCEWithLogitsLoss()
        self.explainers = None
        self.exp_name = exp_configs.exp_name
        self.bcos_visual = exp_configs.bcos_visual
        self.which_model = exp_configs.which_model

        if self.use_gpu and torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif self.use_gpu and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        if exp_configs.mode == "train":
            self.epochs = exp_configs.epochs
            self.lr = exp_configs.lr
            self.weight_decay = exp_configs.weight_decay
            self.ckpt_dir = exp_configs.ckpt_dir
            self.train_loader = data_loader['train']
            self.valid_loader = data_loader['valid']
            self.test_loader = data_loader['test']
            # Initialize model.
            self.model = self.init_model()
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            self.result_dir = exp_configs.result_dir

        if exp_configs.mode == "test":
            self.model_path = exp_configs.test_model_path
            self.result_dir = self.model_path + "/results"
            self.output_dir = self.model_path + "/output"
            self.valid_loader = data_loader['valid']
            self.test_loader = data_loader['test']
            self.model = self.init_model()
            self.load_model()

    def init_model(self):
        print(self.which_model)
        if self.which_model == "resnet":
            # Prepare model, input dim=1 because input x-ray images are gray scale.
            model = resnet50(pretrained=False, num_classes=len(self.TRAIN_DISEASES))
            model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
            model = model.to(self.device)
            return model
        elif self.which_model == "bcos-resnet":
            model = resnet18()
            model = model.to(self.device)
            return model
        elif self.which_model == "bagnet":
            model = bagnet17()
            model = model.to(self.device)
            return model
        elif self.which_model == "cam":
            model = cam_resnet50()
            model = model.to(self.device)
            return model
        elif self.which_model == "calm":
            model = calm_resnet50()
            model = model.to(self.device)
            return model

    def load_model(self):
        model_dir = self.model_path + "/ckpt"
        model_path = os.path.join(model_dir, 'best_classifier.pth')
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))

    def train_and_evaluate_epochs(self):
        best_valid_auc = 0.0
        for epoch in range(1, self.epochs + 1):
            with tqdm(self.train_loader, unit="batch", disable=self.disable_tqdm) as bar:
                self.train(bar)
            
            with tqdm(self.valid_loader, unit="batch", disable=self.disable_tqdm) as bar2:
                valid_auc, true, prediction = self.evaluate(bar2, name="Validation")

            if best_valid_auc <= valid_auc:
                best_valid_auc = valid_auc
                print(f"Saving best model at epoch {epoch}")
                torch.save(self.model.state_dict(), '{:}/best_classifier.pth'.format(self.ckpt_dir))

        pred_path = os.path.join(self.result_dir, 'validation_pred.txt')
        true_path = os.path.join(self.result_dir, 'validation_true.txt')
        np.savetxt(pred_path, prediction)
        np.savetxt(true_path, true)

        self.get_optimal_thresholds(true, prediction)

    def test_epochs(self):
        with tqdm(self.test_loader, unit="batch", disable=self.disable_tqdm) as bar2:
            test_auc, true, prediction = self.evaluate(bar2, name="Test")
            

        print(f"Best Test AUC: {test_auc}")

        pred_path = os.path.join(self.result_dir, 'test_pred.txt')
        true_path = os.path.join(self.result_dir, 'test_true.txt')
        np.savetxt(pred_path, prediction)
        np.savetxt(true_path, true)

    def extend_channels(self, img):
        img = img.repeat(1, 3, 1, 1)

        img = img - torch.min(img)
        img = img / torch.max(img)

        return torch.cat((img, 1-img), dim=1)

    def train(self, data_loader):
        """
        Trains the model on the training data using the specified optimizer and loss criterion.

        Args:
            model (torch.nn.Module): The PyTorch model to train.
            train_loader (torch.utils.data.DataLoader): The PyTorch DataLoader object containing the training data.
            optimizer (torch.optim.Optimizer): The PyTorch optimizer to use for training.
            criterion (torch.nn.modules.loss._Loss): The PyTorch loss criterion to use for training.
            device (str or torch.device): The device to use for training (e.g., "cpu" or "cuda").

        Returns:
            Tuple of float and int: A tuple containing the average training loss and the total number of correct
            predictions during training.

        """
        # Set model to training mode
        self.model.train()

        # Set metrics
        total_loss = 0.0
        total = 0

        # Train model
        for batch in data_loader:
            # Move data to device
            if torch.backends.mps.is_available():
                data, target = batch["img"], batch["label"].float().to(self.device)
            else: 
                data, target = batch["img"], batch["label"].to(self.device)

            if self.which_model == "bcos-resnet":
                data = self.extend_channels(data).to(self.device)
            else:
                data = data.to(self.device)

            # Zero the parameter gradients
            self.optimizer.zero_grad()
            # Forward pass
            output = self.model(data)
            # Calculate loss
            loss = self.criterion(output, target)
            # Backward pass
            loss.backward()
            # Update weights
            self.optimizer.step()
            # Update Total Loss
            total_loss += loss.item() * self.batch_size
            total += self.batch_size
            data_loader.set_postfix(loss=total_loss / total)
            
        # log metrics to wandb
        if self.use_wandb: 
            wandb.log({"Training Loss": total_loss / total})

    def evaluate(self, data_loader, name):
        """
        Evaluates the model on the validation data using the specified loss criterion.

        Args:
            model (torch.nn.Module): The PyTorch model to evaluate.
            val_loader (torch.utils.data.DataLoader): The PyTorch DataLoader object containing the validation data.
            criterion (torch.nn.modules.loss._Loss): The PyTorch loss criterion to use for evaluation.
            device (str or torch.device): The device to use for evaluation (e.g., "cpu" or "cuda").

        Returns:
            Tuple of float and int: A tuple containing the average validation loss and the total number of correct
            predictions during evaluation.

        """
        # Set model to evaluation mode
        self.model.eval()

        # Set metrics
        total_loss = 0.0
        total = 0

        # Set predictions and targets
        pred = []
        true = []

        # Evaluate model
        with torch.no_grad():
            for batch in data_loader:
                # Move data to device
                if torch.backends.mps.is_available():
                    data, target = batch["img"], batch["label"].float().to(self.device)
                else: 
                    data, target = batch["img"], batch["label"].to(self.device)


                data = data.to(self.device)

                # Forward pass
                output = self.model(data)

                # Calculate loss
                loss = self.criterion(output, target)

                # Update Total Loss
                total_loss += loss.item() * self.batch_size
                total += self.batch_size
                data_loader.set_postfix(loss=total_loss / total)

                # Append predictions and targets
                pred.append(torch.sigmoid(output).detach().cpu())
                true.append(target.detach().cpu())

        # Concatenate predictions and targets
        true = torch.concatenate(true)
        pred = torch.concatenate(pred)

        # Calculate metrics
        accuracy, precision, recall, f1, conf_matrix, auc = self.calculate_metrics(pred, true)

        # log metrics to wandb
        if self.use_wandb: 
            table = wandb.Table(columns=["TN/FN", "FP/TP"],  
                                data=conf_matrix.detach().cpu().numpy())
            
            wandb.log({name+" Accuracy": accuracy, 
                        name+" Loss": total_loss / total, 
                        name+" Precision": precision, 
                        name+" Recall": recall,
                        name+" F1": f1,
                        name+" ROC AUC": auc,
                        "Confusion Matrix "+name: table
                        })

        return auc, true.numpy(), pred.numpy()

    def calculate_metrics(self, predictions, true):
        # Calculate Confusion Matrix 
        confmat = BinaryConfusionMatrix()
        conf_matrix = confmat(predictions, true)

        # Calculate Metrics
        # Extract True Positives, True Negatives, False Positives, and False Negatives
        TP = conf_matrix[1, 1].item()
        TN = conf_matrix[0, 0].item()
        FP = conf_matrix[0, 1].item()
        FN = conf_matrix[1, 0].item()

        # Calculate accuracy, precision, recall, F1 score and ROC-AUC
        accuracy = (TP + TN) / (TP + TN + FP + FN)

        if (TP + FP) == 0:
            precision = 0
        else:
            precision = TP / (TP + FP)

        if (TP + FN) == 0:
            recall = 0
        else:
            recall = TP / (TP + FN)

        if (precision + recall) == 0:
            f1 = 0
        else:
            f1 = 2 * (precision * recall) / (precision + recall)
        auc = roc_auc_score(true, predictions)

        return accuracy, precision, recall, f1, conf_matrix, auc
    
    def get_optimal_thresholds(self, true, pred):
        best_threshold = {}
        threshold = []

        for i in range(len(self.TRAIN_DISEASES)):
            disease = self.TRAIN_DISEASES[i]
            statics = {}
            p = pred[:, i]
            t = true[:, i]
            statics['fpr'], statics['tpr'], statics['threshold'] = roc_curve(t, p, pos_label=1)
            sensitivity = statics['tpr']
            specificity = 1 - statics['fpr']
            sum = sensitivity + specificity  # this is Youden index
            best_t = statics['threshold'][np.argmax(sum)]
            best_threshold[disease] = best_t
            threshold.append(best_t)
        threshold = np.asarray(threshold)

        path = os.path.join(self.result_dir, 'best_threshold.txt')
        np.savetxt(path, threshold)

    def set_explainer(self, which_explainer):
        if which_explainer == 'gradientmethods1':
            if self.which_model == "resnet":
                self.explainers = [InputGradient_explainer(self.model), 
                                    InputGradient_explainer(self.model, noise=True),
                                    InputXGradient_explainer(self.model),
                                    InputXGradient_explainer(self.model, noise=True),
                                    GuidedGCam_explainer(self.model, layer=self.model.layer4[2].conv3),
                                    GuidedGCam_explainer(self.model, layer=self.model.layer4[2].conv3 ,noise=True), 
                                    GuidedBackprop_explainer(self.model), 
                                    GuidedBackprop_explainer(self.model, noise=True),
                                    LRP_explainer(self.model),
                                    LRP_explainer(self.model, noise=True),
                                    ]
            elif self.which_model == "bcos-resnet":
                self.explainers = [InputGradient_explainer(self.model), 
                                    InputGradient_explainer(self.model, noise=True),
                                    InputXGradient_explainer(self.model),
                                    InputXGradient_explainer(self.model, noise=True),
                                    GuidedGCam_explainer(self.model, layer=self.model.fc),
                                    GuidedGCam_explainer(self.model, layer=self.model.fc ,noise=True), 
                                    GuidedBackprop_explainer(self.model), 
                                    GuidedBackprop_explainer(self.model, noise=True),
                                    LRP_explainer(self.model),
                                    LRP_explainer(self.model, noise=True),
                                    ]

        if which_explainer == 'layerattribution':
            if self.which_model == "resnet":
                self.explainers = [GCam_explainer(self.model, layer=self.model.layer4[2].conv3), 
                                    LayerGradientXActivation_explainer(self.model, layer=self.model.layer4[2].conv3), 
                                    LayerGradientShap_explainer(self.model, layer=self.model.layer4[2].conv3, 
                                                                device=self.device, baseline=torch.randn(20, 1, 320, 320)), 
                                    LayerLRP_explainer(self.model, layer=self.model.layer4[2].conv3), 
                                    LayerConductance_explainer(self.model, layer=self.model.layer4[2].conv3), 
                                    LayerActivation_explainer(self.model, layer=self.model.layer4[2].conv3),
                                    ]
            elif self.which_model == "bcos-resnet":
                self.explainers = [GCam_explainer(self.model, layer=self.model.fc), 
                                    LayerGradientXActivation_explainer(self.model, layer=self.model.fc), 
                                    LayerGradientShap_explainer(self.model, layer=self.model.fc, 
                                                                device=self.device, baseline=torch.randn(20, 6, 320, 320)), 
                                    #LayerLRP_explainer(self.model, layer=self.model.fc), 
                                    LayerConductance_explainer(self.model, layer=self.model.fc), 
                                    LayerActivation_explainer(self.model, layer=self.model.fc),
                                    ]
            
        if which_explainer == 'gradientmethods2':
            self.explainers = [IntegratedGradient_explainer(self.model),
                                #IntegratedGradient_explainer(self.model, noise=True),
                                ]

        if which_explainer == "lime":
            self.explainers = [Lime_explainer(self.model, mask="slic", device=self.device), 
                                Lime_explainer(self.model, mask="quickshift", device=self.device), 
                                Lime_explainer(self.model, mask="felzenszwalb", device=self.device), 
                                Lime_explainer(self.model, mask="watershed", device=self.device), 
                                Lime_explainer(self.model, mask="morphological_chan_vese", device=self.device), 
                                Lime_explainer(self.model, mask="inverse_gaussian_gradient", device=self.device)
                                ]
            
        if which_explainer == "shapley": 
            self.explainers = [ShapleyValues_explainer(self.model, mask="slic", device=self.device), 
                                ShapleyValues_explainer(self.model, mask="quickshift", device=self.device), 
                                ShapleyValues_explainer(self.model, mask="felzenszwalb", device=self.device),  
                                ShapleyValues_explainer(self.model, mask="inverse_gaussian_gradient", device=self.device)
                                ]
            
        if which_explainer == "contrastive":
            self.explainers = [gif_explainer(self.model)]

    def get_attributes(self, img, label_idx, positive_only=True):
        """
        Get the attributions of the image for the given label index.
        """
        img = img.to(self.device)
        attr_maps = self.explainer.get_attributions(input=img, target_label_idx=label_idx, positive_only=positive_only)
        return attr_maps
    
    def explanation_mode(self, model, active=True):
        for mod in model.modules():
            if hasattr(mod, "explanation_mode"):
                mod.explanation_mode(active)
        
    def get_sensitivity_ncc(self, num_samples, norm_dataloader, name, confounder, sign, feature_ratio = None, ratio=0.1, figsize= (20,12), label_idx=0):
            
            replace_relu(self.model, 'model')

            # Setup
            sensitivity_values = [[] for _ in range(len(self.explainers))]
            ncc_values = [[] for _ in range(len(self.explainers))]

            data_loader_cont = iter(self.valid_loader)
            data_loader_norm = iter(norm_dataloader)

            fig, axes = plt.subplots(nrows=len(self.explainers)+1, ncols=6, figsize=figsize)

            iterations = 0
            while iterations < num_samples:

                ############################################################
                ############################################################

                spu_data = next(data_loader_cont)
                norm_data = next(data_loader_norm)

                while spu_data['contaim_label'] != 1:
                    spu_data = next(data_loader_cont)
                    norm_data = next(data_loader_norm)

                spu_img = spu_data['img']
                norm_img = norm_data['img']

                spu_img_norm = spu_img - torch.min(spu_img)
                spu_img_norm = spu_img_norm / torch.max(spu_img_norm)

                norm_img_norm = norm_img - torch.min(norm_img)
                norm_img_norm = norm_img_norm / torch.max(norm_img_norm)

                ############################################################
                ############################################################
                self.model.eval()

                if self.which_model == "bcos-resnet":
                    self.explanation_mode(self.model, active=True)
                    spu_img = self.extend_channels(spu_img).to(self.device)
                    norm_img = self.extend_channels(norm_img).to(self.device)
                elif self.which_model == "resnet":
                    spu_img = spu_img.to(self.device)
                    norm_img = norm_img.to(self.device)

                spu_y_pred = torch.sigmoid(self.model(spu_img)).round()
                norm_y_pred = torch.sigmoid(self.model(norm_img)).round()

                if spu_y_pred != norm_y_pred:

                    if iterations < 3: 
                        axes[0][iterations].imshow(spu_img_norm.cpu().squeeze(0).squeeze(0), cmap="gray")
                        axes[0][iterations].set_title(f"Predicted: {spu_y_pred.item()}")
                        axes[0][iterations+3].imshow(norm_img_norm.cpu().squeeze(0).squeeze(0), cmap="gray")
                        axes[0][iterations+3].set_title(f"Predicted: {norm_y_pred.item()}")

                    for l, explainer in enumerate(self.explainers):
                        if sign == "absolute_value":
                            spu_attr = np.abs(explainer.get_attributions(spu_img, label_idx))
                            norm_attr = np.abs(explainer.get_attributions(norm_img, label_idx))
                        elif sign == "positive":
                            spu_attr = explainer.get_attributions(spu_img, label_idx)
                            spu_attr[spu_attr < 0] = 0
                            norm_attr = explainer.get_attributions(norm_img, label_idx)
                            norm_attr[norm_attr < 0] = 0
                        elif sign == "all":
                            spu_attr = explainer.get_attributions(spu_img, label_idx)
                            norm_attr = explainer.get_attributions(norm_img, label_idx)
                        
                        if iterations < 3:
                            if self.which_model == "resnet" or ((self.which_model == "bcos-resnet") & (self.bcos_visual==False)):
                                if self.which_model == "bcos-resnet":
                                    spu_attr = np.expand_dims(np.mean(spu_attr, axis=0), axis=0)
                                    norm_attr = np.expand_dims(np.mean(norm_attr, axis=0), axis=0)
                                    #torch.max(torch.from_numpy(norm_attr), dim=0, keepdim=True).numpy()
                                    #np.expand_dims(np.mean(norm_attr, axis=0), axis=0)

                                if feature_ratio is None:
                                    fig, _ = visualize_image_attr(attr=np.transpose(spu_attr,(1,2,0)),
                                                            original_image=np.transpose(spu_img_norm.detach().cpu().squeeze(0).numpy(),(1,2,0)),
                                                            method='heat_map',
                                                            show_colorbar=True,
                                                            sign="all",
                                                            outlier_perc=1,
                                                            plt_fig_axis=(fig, axes[l+1][iterations]),
                                                            use_pyplot=False,
                                                            title="Attribution"
                                                            )  
                                    
                                    fig, _ = visualize_image_attr(attr=np.transpose(norm_attr,(1,2,0)),
                                                            original_image=np.transpose(spu_img_norm.detach().cpu().squeeze(0).numpy(),(1,2,0)),
                                                            method='heat_map',
                                                            show_colorbar=True,
                                                            sign="all",
                                                            outlier_perc=1,
                                                            plt_fig_axis=(fig, axes[l+1][iterations+3]),
                                                            use_pyplot=False,
                                                            title="Attribution"
                                                            )  
                                else: 
                                    important_features = extract_features(spu_attr, ratio = feature_ratio).to(self.device)
                                    axes[l+1][iterations].imshow((important_features*spu_img_norm).cpu().squeeze(0).squeeze(0), cmap=LinearSegmentedColormap.from_list("RdWhGn", ["red", "white", "green"]),vmin=-1, vmax=1)
                                    important_features = extract_features(norm_attr, ratio = feature_ratio).to(self.device)
                                    axes[l+1][iterations+3].imshow((important_features*norm_img_norm).cpu().squeeze(0).squeeze(0), cmap=LinearSegmentedColormap.from_list("RdWhGn", ["red", "white", "green"]),vmin=-1, vmax=1)

                            elif self.which_model == "bcos-resnet":
                                axes[l+1][iterations].imshow(grad_to_img(spu_img[0].detach(), 
                                                               torch.from_numpy(spu_attr).to(self.device)))
                                axes[l+1][iterations+3].imshow(grad_to_img(norm_img[0].detach(), 
                                                                        torch.from_numpy(norm_attr).to(self.device)))    

                        if iterations == 0:
                            axes[l+1][0].set_ylabel(explainer.name)
                        
                        if self.which_model == "bcos-resnet":
                            spu_attr = np.mean(spu_attr, axis=0)
                            norm_attr = np.mean(norm_attr, axis=0)
                        elif self.which_model == "resnet":
                            spu_attr = spu_attr.squeeze(0)
                            norm_attr = norm_attr.squeeze(0)
                        
                        #spu_attr = to_numpy(spu_attr).squeeze(0)
                        hitts = sstt(spu_attr, confounder=confounder, ratio=ratio)
                        nccs = ncc(spu_attr, norm_attr)
                        ncc_values[l].append(nccs)
                        sensitivity_values[l].append(hitts)

                    iterations += 1

            sensitivity_values = np.asarray(sensitivity_values)
            ncc_values = np.asarray(ncc_values)

            mean_ncc = np.mean(ncc_values, axis=1)
            mean_sensitivity = np.mean(sensitivity_values, axis=1)

            for ax in axes.flatten():
                ax.set_xticks([])
                ax.set_yticks([])
                ax.tick_params(axis='both', which='both', length=0)

            fig.tight_layout()

            # Save the figure
            fig.savefig(os.path.join(self.output_dir, f'attribution_maps_{name}_{sign}.png'))

            names = [explainer.name for explainer in self.explainers]   

            path = os.path.join(self.result_dir, 'names_with_'+name+'_'+sign+'.txt')
            np.savetxt(path, names, fmt="%s")
            path = os.path.join(self.result_dir, 'cs_with_'+name+'_'+sign+'.txt')
            np.savetxt(path, mean_sensitivity)
            path = os.path.join(self.result_dir, 'ncc_with_'+name+'_'+sign+'.txt')
            np.savetxt(path, mean_ncc)

            if self.use_wandb:
                wandb.log({name: fig})

                data1 = [[name, sens] for (name, sens) in zip(names, mean_sensitivity)]
                data2 = [[name, ncc] for (name, ncc) in zip(names, mean_ncc)]

                table1 = wandb.Table(data=data1, columns=["Explanation Method", "Confounder Sensitivity"])
                table2 = wandb.Table(data=data2, columns=["Explanation Method", "Normalized Cross Correlation"])

                wandb.log({"bar_cs_"+name+'_'+sign : wandb.plot.bar(table1, "Explanation Method",
                        "Confounder Sensitivity", title="Confounder Sensitivity per Explanation " + name+'_'+sign)})
                
                wandb.log({"bar_ncc_"+name+'_'+sign : wandb.plot.bar(table2, "Explanation Method",
                        "Normalized Cross Correlation", title="NCC per Explanation " + name+'_'+sign)})

                

