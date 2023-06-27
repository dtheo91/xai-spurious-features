# Import essential libraries
import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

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
from utils.attribution_utils import ncc, cs, complexity, compactness, flip_ratio

# Explanations
from posthoc_explanations.explainers import InputGradient_explainer, IntegratedGradient_explainer, GuidedBackprop_explainer, LRP_explainer, InputXGradient_explainer, DeepLift_explainer
from posthoc_explanations.explainers import GCam_explainer, GuidedGCam_explainer
from posthoc_explanations.explainers import ShapleyValues_explainer, Lime_explainer, Occlusion_explainer
from posthoc_explanations.explainers import gif_explainer
from posthoc_explanations.DeepTaylor import model_flattening, ActivationStoringNet, DTD

# Util for explanations
from utils.attribution_utils import replace_relu, create_sparse_mask, create_calibrated_sparse_mask, create_expanded_confounder
from utils.attribution_utils import create_visual, create_visible_mask, plot_attributions, get_attribution, get_attribution_DTD
from utils.attribution_utils import plot_masks
from utils.attribution_utils import create_tag, create_grid

import copy
import plotly.express as px
import pandas as pd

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
        self.random_explainers = None
        self.exp_name = exp_configs.exp_name
        self.which_model = exp_configs.which_model
        self.model_randomize = None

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

    def extend_channels(self, img): #put in utils
        img = img.repeat(1, 3, 1, 1)
        img = img - torch.min(img)
        img = img / torch.max(img)
        return torch.cat((img, 1-img), dim=1)

    def explanation_mode(self, model, active=True): #put in utils
        for mod in model.modules():
            if hasattr(mod, "explanation_mode"):
                mod.explanation_mode(active)

    def set_explainer(self, which_explainer):
        model_randomize = copy.deepcopy(self.model)

        layers = [model_randomize.fc] #model_randomize.layer4, model_randomize.layer3 model_randomize.layer2, model_randomize.layer1, model_randomize.conv1
        for j, layer in enumerate(layers):
            if j == 0 or j == 5:
                layer.weight.detach().uniform_(-1,1)
                if j == 0:
                    layer.bias.detach().uniform_(-1,1)
            else:
                for block in layer:
                    block.conv1.weight.detach().uniform_(-1,1)
                    block.conv2.weight.detach().uniform_(-1,1)
                    block.conv3.weight.detach().uniform_(-1,1)
                    if block.downsample:
                        block.downsample[0].weight.detach().uniform_(-1,1)

        self.model_randomize = model_randomize

        if which_explainer == 'gradient_methods':
            self.explainers = [InputGradient_explainer(self.model), 
                                InputGradient_explainer(self.model, noise=True, nt_samples=10, nt_type="smoothgrad"),
                                InputXGradient_explainer(self.model),
                                GuidedBackprop_explainer(self.model), 
                                LRP_explainer(self.model),
                                IntegratedGradient_explainer(self.model),
                                DeepLift_explainer(self.model),
                                DTD(),
                                ]
            
            self.random_explainers = [InputGradient_explainer(self.model_randomize),
                                        InputGradient_explainer(self.model_randomize, noise=True, nt_samples=10, nt_type="smoothgrad"),
                                        InputXGradient_explainer(self.model_randomize),
                                        GuidedBackprop_explainer(self.model_randomize), 
                                        LRP_explainer(self.model_randomize),
                                        IntegratedGradient_explainer(self.model_randomize),
                                        DeepLift_explainer(self.model_randomize),
                                        DTD(),
                                        ]

        if which_explainer == 'cam_methods':
            self.explainers = [GCam_explainer(self.model, layer=self.model.layer4[2].conv3), 
                                    GuidedGCam_explainer(self.model, layer=self.model.layer4[2].conv3),
                                    ]
            
            self.random_explainers = [GCam_explainer(self.model_randomize, layer=model_randomize.layer4[2].conv3),
                                        GuidedGCam_explainer(self.model_randomize, layer=model_randomize.layer4[2].conv3)
                                        ]
            
        if which_explainer == "perturbation_methods":
            grid = create_grid()
            self.explainers = [Lime_explainer(self.model, "own", grid, device=self.device),
                                Occlusion_explainer(self.model),
                                ShapleyValues_explainer(self.model, "own", grid, device=self.device)
                                ]
            
            self.random_explainers = [Lime_explainer(self.model_randomize, "own", grid, device=self.device),
                                        Occlusion_explainer(self.model_randomize),
                                        ShapleyValues_explainer(self.model_randomize, "own", grid, device=self.device)
                                        ]
            
        if which_explainer == "contrastive":
            self.explainers = [gif_explainer(self.model)]
        
    def evaluate_attribution(self, num_samples, norm_dataloader, name, type, font_path):

        # Setup Model 
        replace_relu(self.model, 'model')
        self.model.eval()
        self.model_randomize.eval()

        if type == "tag":
            confounder = create_tag(font_path)   
            ratio = 0.00427734375 # Equivalent to taking 438 pixels from 320x320 pixels  
            expanded_confounder = create_expanded_confounder(confounder) # TODO: Change for resize, perturbation methods

        # Setup Metrics
        sensitivity_values = [[] for _ in range(len(self.explainers))] # Model
        ncc_random_values = [[] for _ in range(len(self.explainers))] # Model
        target_sensitivity_values = [[] for _ in range(len(self.explainers))] # Model
        flip_ratio_values = [[] for _ in range(len(self.explainers))] # Model
        complexity_values = [[] for _ in range(len(self.explainers))] # User
        compactness_values = [[] for _ in range(len(self.explainers))] # User
        sensitivity_values_user = [[] for _ in range(len(self.explainers))] # User

        # Setup Dataloaders
        data_loader_cont = iter(self.test_loader)
        data_loader_norm = iter(norm_dataloader)

        if name == "gradient_methods":
            # For plotting
            figsize = (10, 15)
            colormap_spider = {'Input Gradient': 'dodgerblue', 'SmoothGrad': 'gold', 
                                'InputXGradient': 'darkorange', 'LRP': 'red', 'GuidedBackprop': 'green',
                                'DeepLift': 'purple', 'IntegratedGradient': 'black', 'DeepTaylor': 'pink'}
            ########## For DeepTaylor Decomposition ##########
            module_list = model_flattening(self.model)
            act_store_model = ActivationStoringNet(module_list)
            module_list_random = model_flattening(self.model_randomize)
            act_store_model_random = ActivationStoringNet(module_list_random)
            ##################################################
        elif name == "perturbation_methods":
            # For plotting
            figsize = (10, 10)
        elif name == "cam_methods":
            # For plotting
            figsize = (10, 10)

        # Setup Figure
        # 1. Feature Attribution Figure
        fig, axes = plt.subplots(nrows=len(self.explainers)+1, ncols=6, figsize=figsize)
        # 2. Mask Figure
        fig_mask, axes2 = plt.subplots(nrows=len(self.explainers)+1, ncols=6, figsize=figsize)

        iterations = 0
        with torch.no_grad():
            while iterations < num_samples:

                ######### Sampling Policy #########
                spu_data = next(data_loader_cont)
                norm_data = next(data_loader_norm)

                while int(spu_data['label'].item()) != 0 & int(spu_data['contaim_label'].item()) != 1:
                    spu_data = next(data_loader_cont)
                    norm_data = next(data_loader_norm)

                spu_img = spu_data['img'].to(self.device)
                norm_img = norm_data['img'].to(self.device)

                spu_y_pred = torch.sigmoid(self.model(spu_img)).round()
                norm_y_pred = torch.sigmoid(self.model(norm_img)).round()

                if spu_y_pred == 1 and norm_y_pred==0:
                #####################################

                    for l, explainer in enumerate(self.explainers):
                        ####### Get Attributions ########
                        if explainer.name == "DeepTaylor":
                            spu_attr, norm_attr, spu_attr_random = get_attribution_DTD(explainer, spu_img, norm_img, act_store_model, act_store_model_random)
                        else:
                            spu_attr, norm_attr, spu_attr_random = get_attribution(explainer, self.random_explainers[l], spu_img, norm_img)
                        #########################################

                        if name == "gradient_methods" or name == "cam_methods": # TODO: CAM Method has only positive values...
                            spu_attr_sign = np.abs(spu_attr)
                            norm_attr_sign = np.abs(norm_attr)
                            spu_attr_random_sign = np.abs(spu_attr_random)
                        elif name == "perturbation_methods":
                            spu_attr_sign = np.clip(spu_attr, 0, None)
                            norm_attr_sign = np.clip(norm_attr, 0, None)
                            spu_attr_random_sign = np.clip(spu_attr_random, 0, None)

                        ######## Create Visual and Masks ########
                        if name == "gradient_methods":
                            spu_attr_visible = create_visual(spu_attr_sign.squeeze(0), clip=99.0, smooth=5.0)
                            norm_attr_visible = create_visual(norm_attr_sign.squeeze(0), clip=99.0, smooth=5.0)
                            sparse_mask = create_sparse_mask(spu_attr_sign, ratio = ratio)
                        elif explainer.name == "Rise":
                            pass
                        elif name == "perturbation_methods":
                            spu_attr_visible = create_visual(spu_attr_sign.squeeze(0), clip=None, smooth=None)
                            norm_attr_visible = create_visual(norm_attr_sign.squeeze(0), clip=None, smooth=None)
                            sparse_mask = create_calibrated_sparse_mask(spu_attr_sign, num_superpixels=4)
                        elif explainer.name == "Guided GradCam":
                            spu_attr_visible = create_visual(spu_attr_sign.squeeze(0), clip=99.0, smooth=5.0)
                            norm_attr_visible = create_visual(norm_attr_sign.squeeze(0), clip=99.0, smooth=5.0)
                            sparse_mask = create_sparse_mask(spu_attr_sign, ratio = ratio)
                        elif name == "cam_methods":
                            spu_attr_visible = create_visual(spu_attr_sign.squeeze(0), clip=None, smooth=None)
                            norm_attr_visible = create_visual(norm_attr_sign.squeeze(0), clip=None, smooth=None)
                            sparse_mask = create_calibrated_sparse_mask(spu_attr_sign, num_superpixels=7)

                        visible_mask = create_visible_mask(spu_attr_visible, threshold=0.1)
                        print(sparse_mask[sparse_mask != 0].flatten().shape)
                        #########################################

                        ######## Plot Images #########
                        if iterations < 3: 
                            plot_attributions(axes, l, iterations, spu_img, spu_attr_visible, 
                                              norm_img, norm_attr_visible, explainer.name)
                            plot_masks(axes2, l, iterations, spu_img, sparse_mask, visible_mask, explainer.name)
                        #########################################

                        ####### Calculate Metrics ########        
                        # Confounder Sensitivity
                        sensitivity_values[l].append(cs(sparse_mask, confounder))
                        # Confounder Sensitivity User 
                        sensitivity_values_user[l].append(cs(visible_mask, confounder))
                        # Target Sensitivity
                        target_sensitivity_values[l].append(ncc(spu_attr, norm_attr))
                        # Flip Ratio
                        flip_ratio_values[l].append(flip_ratio(spu_img, self.model, torch.from_numpy(sparse_mask).to(self.device)))
                        # Model randomization
                        ncc_random_values[l].append(ncc(spu_attr_random_sign, spu_attr_sign))
                        # Complexity
                        complexity_values[l].append(complexity(spu_attr_visible))
                        # Compactness
                        compactness_values[l].append(compactness(visible_mask, expanded_confounder))
                        #########################################

                    iterations += 1

            ####### Take Mean of all Metrics ########
            mean_sensitivity = np.mean(np.asarray(sensitivity_values), axis=1) 
            mean_ncc = 1-(np.mean( ((np.asarray(target_sensitivity_values)+1) / 2), axis=1))
            mean_flip_ratio = np.mean((np.asarray(flip_ratio_values)-1)*-1, axis=1)
            mean_ncc_random = 1-np.mean(np.asarray(ncc_random_values), axis=1)
            mean_complexity = np.mean(np.asarray(complexity_values), axis=1)
            mean_compactness = np.mean(np.asarray(compactness_values), axis=1)
            mean_sensitivity_user = np.mean(np.asarray(sensitivity_values_user), axis=1)
            #########################################

            ###########  LOGGING  ###########
            fig.tight_layout()
            fig.savefig(os.path.join(self.output_dir, f'attribution_maps_{name}.png'))

            fig_mask.tight_layout()
            fig_mask.savefig(os.path.join(self.output_dir, f'masks_{name}.png'))

            names = [explainer.name for explainer in self.explainers]   
            path = os.path.join(self.result_dir, name+'_names.txt')

            np.savetxt(path, names, fmt="%s")
            path = os.path.join(self.result_dir, name+'_faithful.txt')
            np.savetxt(path, mean_flip_ratio)
            path = os.path.join(self.result_dir, name+'_complete_model.txt')
            np.savetxt(path, mean_sensitivity)
            path = os.path.join(self.result_dir, name+'_contrastive.txt')
            np.savetxt(path, mean_ncc)
            path = os.path.join(self.result_dir, name+'dependent_on_model.txt')
            np.savetxt(path, mean_ncc_random)
            path = os.path.join(self.result_dir, name+'complete_user.txt')
            np.savetxt(path, mean_sensitivity_user)
            path = os.path.join(self.result_dir, name+'complex.txt')
            np.savetxt(path, mean_complexity)
            path = os.path.join(self.result_dir, name+'compact.txt')
            np.savetxt(path, mean_compactness)

            ####### Spider Plot ########
            r = []
            for i in range(len(self.explainers)):
                r.append(mean_flip_ratio[i].item())
                r.append(mean_ncc[i].item())
                r.append(mean_compactness[i].item())
                r.append(mean_complexity[i].item())
                r.append(mean_sensitivity_user[i].item())
                r.append(mean_ncc_random[i].item())

            CATEGORIES = []
            CATEGORIES_SINGLE = ['Faithful', 'Contrastive', "Compact", "Simple", "Complete", 'Model Dependent']
            for _ in range(len(self.explainers)):
                CATEGORIES = CATEGORIES + CATEGORIES_SINGLE

            METHODS = []
            for explainer in self.explainers:
                for _ in range(len(CATEGORIES_SINGLE)):
                    METHODS.append(explainer.name)

            df = pd.DataFrame(dict(
                    value = r,
                    variable = CATEGORIES, 
                    Method = METHODS))
           
            fig_spider = px.line_polar(df, r = 'value', theta = 'variable', line_close = True,
                                color = 'Method', color_discrete_map =colormap_spider, 
                                range_r=[0, 1])
            
            fig_spider.write_image(os.path.join(self.output_dir, f'spiderplot_{name}.png'))
            #########################################

            if self.use_wandb:
                wandb.log({name+"_attributions": fig})
                wandb.log({name+"_masks": fig_mask})
                wandb.log({name+"_spiderplot": fig_spider})
            #########################################

                

