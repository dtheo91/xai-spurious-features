# Import essential libraries
import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

# Import Model
from torchvision.models import resnet50

# Import Logger
from tqdm import tqdm
import wandb

# Import Metrics
from torchmetrics.classification import BinaryConfusionMatrix
from sklearn.metrics import roc_curve, roc_auc_score
from posthoc_explanations.explainers import InputGradient_explainer
from utils.utils import visualize_image_attr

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
        self.explainer = None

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
        # Prepare model, input dim=1 because input x-ray images are gray scale.
        model = resnet50(pretrained=False, num_classes=len(self.TRAIN_DISEASES))
        model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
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
                data, target = batch["img"].to(self.device), batch["label"].float().to(self.device)
            else: 
                data, target = batch["img"].to(self.device), batch["label"].to(self.device)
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
                    data, target = batch["img"].to(self.device), batch["label"].float().to(self.device)
                else: 
                    data, target = batch["img"].to(self.device), batch["label"].to(self.device)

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
        labels = np.arange(len(self.TRAIN_DISEASES))
        if which_explainer == 'inputgradient':
            self.explainer = InputGradient_explainer(self.model, labels)

    def get_attributes(self, img, label_idx, positive_only=True):
        """
        Get the attributions of the image for the given label index.
        """
        img = img.to(self.device)
        attr_maps = self.explainer.get_attributions(input=img, target_label_idx=label_idx, positive_only=positive_only)
        return attr_maps
        
    def show_attribution_maps(self):
        plot_names = ['Contaminated_Label_1_Validation', 'Contaminated_Label_0_Validation']
        data_loader = iter(self.valid_loader)
        for h in range(2):
            num_cols = 3
            fig, axes = plt.subplots(nrows=2, ncols=num_cols)
            for i in range(num_cols):
                # Load an image
                data_dict = next(data_loader)
                while data_dict["contaim_label"] == h:
                    data_dict = next(data_loader)

                data, target, target_cont = data_dict["img"].to(self.device), data_dict["label"].to(self.device), data_dict["contaim_label"].to(self.device)
                attribution = self.explainer.get_attributions(input=data, target_label_idx=0)

                data = data - torch.min(data)
                data = data / torch.max(data)
                
                # Plot
                fig, _ = visualize_image_attr(attr=np.transpose(attribution,(1,2,0)),
                                            original_image=np.transpose(data.detach().cpu().squeeze(0).numpy(),(1,2,0)),
                                            method='original_image',
                                            plt_fig_axis=(fig, axes[0][i]),
                                            use_pyplot=False,
                                            title=f"L: {int(target.item())}, C: {int(target_cont.item())}"
                                            )   
                
                fig, _ = visualize_image_attr(attr=np.transpose(attribution,(1,2,0)),
                                            original_image=np.transpose(data.detach().cpu().squeeze(0).numpy(),(1,2,0)),
                                            method='heat_map',
                                            show_colorbar=True,
                                            sign='positive',
                                            outlier_perc=1,
                                            plt_fig_axis=(fig, axes[1][i]),
                                            use_pyplot=False,
                                            title="Attribution"
                                            )  
                
            fig.tight_layout()
                
            # Save the figure
            fig.savefig(os.path.join(self.output_dir, f'attribution_maps_{plot_names[h]}.png'))

            # Save the figure to wandb
            if self.use_wandb:
                wandb.log({plot_names[h]: fig})

