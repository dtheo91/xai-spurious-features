# Import essential libraries
import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

# Import Model
from models.bcos import bcos_resnet18, bcos_resnet50
from models.bagnet import bagnet17, bagnet9, bagnet33
#from models.cam import cam_resnet50
from models.calm_cam import calm_resnet50
#from torchvision.models import resnet50
from models.resnet import resnet50

# Import Logger
from tqdm import tqdm
import wandb

# Import Metrics 
from torchmetrics.classification import BinaryConfusionMatrix
from sklearn.metrics import roc_curve, roc_auc_score
from utils.attribution_utils import ncc, cs, complexity, compactness, flip_ratio, extend_channels, normalize

# Explanations
from posthoc_explanations.explainers import InputGradient_explainer, IntegratedGradient_explainer, GuidedBackprop_explainer, LRP_explainer, InputXGradient_explainer, DeepLift_explainer
from posthoc_explanations.explainers import GCam_explainer, GuidedGCam_explainer, Cam_explainer, Calm_explainer, GradCampp_explainer, GuidedGCampp_explainer
from posthoc_explanations.explainers import ShapleyValues_explainer, Lime_explainer, Occlusion_explainer
from posthoc_explanations.explainers import gif_explainer, BCOS_explainer, BAGNET_explainer, Rise_explainer
from posthoc_explanations.DeepTaylor import model_flattening, ActivationStoringNet, DTD

# Util for explanations
from utils.attribution_utils import create_tag, create_stripe, create_obstruction, expanded_confounder_pixel, expanded_confounder_grid
from utils.attribution_utils import replace_relu, create_sparse_mask, create_calibrated_sparse_mask
from utils.attribution_utils import create_visual, create_visible_mask, plot_attributions, get_attribution, get_attribution_DTD
from utils.attribution_utils import plot_masks
from utils.attribution_utils import create_grid

import copy
import plotly.express as px
import pandas as pd

from matplotlib.colors import LinearSegmentedColormap
from skimage.metrics import structural_similarity as ssim

class resnet_solver(object):
    """
    This class is responsible for training and testing ResNet50 models.

    Parameters:
    - exp_configs (object): An object containing experimental configurations.
    - data_loader (dict): A dictionary containing data loaders for training, validation, and testing.

    Attributes:
    - exp_configs (object): Experimental configurations.
    - TRAIN_DISEASES (list): List of diseases for training.
    - use_gpu (bool): Flag indicating whether to use GPU for computations.
    - use_wandb (bool): Flag indicating whether to use Weights & Biases for logging.
    - disable_tqdm (bool): Flag indicating whether to disable tqdm progress bar.
    - batch_size (int): Batch size for training.
    - criterion (torch.nn.BCEWithLogitsLoss): Loss criterion for training.
    - explainers (None): Explanation methods (initialized later).
    - random_explainers (None): Randomized explanation methods (initialized later).
    - exp_name (str): Name of the experiment.
    - which_model (str): Name of the ResNet model.
    - model_randomize (None): Randomized ResNet model (initialized later).
    - device (torch.device): Device for computations (GPU, MPS, or CPU).
    - epochs (int): Number of training epochs.
    - lr (float): Learning rate for optimization.
    - weight_decay (float): Weight decay for optimization.
    - ckpt_dir (str): Directory for saving model checkpoints.
    - train_loader (object): Data loader for training set.
    - valid_loader (object): Data loader for validation set.
    - test_loader (object): Data loader for testing set.
    - model (object): ResNet model.
    - optimizer (torch.optim.Adam): Optimizer for training.
    - result_dir (str): Directory for saving training results.
    - model_path (str): Path to the trained model for testing.
    - output_dir (str): Directory for saving testing outputs.
    """
    def __init__(self, exp_configs, data_loader):
        """
        Initialize the ResNet Solver.

        Parameters:
        - exp_configs (object): An object containing experimental configurations.
        - data_loader (dict): A dictionary containing data loaders for training, validation, and testing.
        """
        self.exp_configs = exp_configs
        self.TRAIN_DISEASES = ["Cardiomegaly"]
        self.use_gpu = exp_configs.use_gpu
        self.use_wandb = exp_configs.use_wandb
        self.disable_tqdm = exp_configs.disable_tqdm
        self.batch_size = exp_configs.batch_size
        self.softmax = exp_configs.use_softmax

        self.explainers = None
        self.random_explainers = None
        self.exp_name = exp_configs.exp_name
        self.which_model = exp_configs.which_model
        self.model_randomize = None
        self.layer_names = None
        self.grid = None

        if self.softmax:
            if self.which_model == "calm":
                self.criterion = torch.nn.NLLLoss()
            else:
                self.criterion = torch.nn.CrossEntropyLoss()
        else:
            if self.which_model == "calm":
                raise NotImplementedError("CALM does not support sigmoid output")
            else:
                self.criterion = torch.nn.BCEWithLogitsLoss()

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
            self.image_dir = self.model_path + "/images"
            self.valid_loader = data_loader['valid']
            self.test_loader = data_loader['test']
            self.model = self.init_model()
            self.load_model()
            self.threshold = np.loadtxt(os.path.join(self.result_dir, 'best_threshold.txt'))

    def init_model(self):
        """
        Initialize the ResNet model based on the specified architecture.

        Returns:
        - model (object): Initialized ResNet model.
        """
        print(self.which_model)
        if self.which_model == "resnet":
            # Prepare model, input dim=1 because input x-ray images are gray scale.
            if self.softmax:
                if len(self.TRAIN_DISEASES) == 1:
                    model = resnet50(pretrained=False, num_classes=len(self.TRAIN_DISEASES)+1)
                else:
                    model = resnet50(pretrained=False, num_classes=len(self.TRAIN_DISEASES))
            else:
                model = resnet50(pretrained=False, num_classes=len(self.TRAIN_DISEASES))
            model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
            model = model.to(self.device)
            return model
        elif self.which_model == "bcos-resnet":
            if self.softmax:
                if len(self.TRAIN_DISEASES) == 1:
                    model = bcos_resnet50(pretrained=False, num_classes=len(self.TRAIN_DISEASES)+1)
                else:
                    model = bcos_resnet50(pretrained=False, num_classes=len(self.TRAIN_DISEASES))
            else:
                model = bcos_resnet50(pretrained=False, num_classes=len(self.TRAIN_DISEASES))
            model = model.to(self.device)
            return model
        elif self.which_model == "bagnet":
            if self.softmax:
                if len(self.TRAIN_DISEASES) == 1:
                    model = bagnet33(pretrained=False, num_classes=len(self.TRAIN_DISEASES)+1)
                else:
                    model = bagnet33(pretrained=False, num_classes=len(self.TRAIN_DISEASES))
            else:
                model = bagnet33(pretrained=False, num_classes=len(self.TRAIN_DISEASES))
            model.conv1 = nn.Conv2d(1, 64, kernel_size=1, stride=1, padding=0, bias=False)
            model = model.to(self.device)
            return model
        elif self.which_model == "cam":
            if self.softmax:
                if len(self.TRAIN_DISEASES) == 1:
                    model = calm_resnet50(pretrained=False, num_classes=len(self.TRAIN_DISEASES)+1, attribution_method='CAM')
                else:
                    model = calm_resnet50(pretrained=False, num_classes=len(self.TRAIN_DISEASES), attribution_method='CAM')
            else:
                model = calm_resnet50(pretrained=False, num_classes=len(self.TRAIN_DISEASES), attribution_method='CAM')
            model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
            model = model.to(self.device)
            return model
        elif self.which_model == "calm":
            if self.softmax:
                if len(self.TRAIN_DISEASES) == 1:
                    model = calm_resnet50(pretrained=False, num_classes=len(self.TRAIN_DISEASES)+1, attribution_method='CALM-ML')
                else:
                    model = calm_resnet50(pretrained=False, num_classes=len(self.TRAIN_DISEASES), attribution_method='CALM-ML')
            else:
                model = calm_resnet50(pretrained=False, num_classes=len(self.TRAIN_DISEASES), attribution_method='CALM-ML')
            model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
            model = model.to(self.device)
            return model

    def load_model(self):
        """
        Load the trained model from the specified model path.
        This method loads the trained model from the saved checkpoint file.
        """
        model_dir = self.model_path + "/ckpt"
        model_path = os.path.join(model_dir, 'best_classifier.pth')
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))

    def train_and_evaluate_epochs(self):
        """
        Train and evaluate the model for multiple epochs.

        This method performs the training and evaluation loop for the specified number of epochs.
        It saves the best model based on the validation AUC score and also saves the predictions
        and true labels for validation data.
        """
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
                self.get_optimal_thresholds(true, prediction)
                pred_path = os.path.join(self.result_dir, 'validation_pred.txt')
                true_path = os.path.join(self.result_dir, 'validation_true.txt')
                valid_auc_path = os.path.join(self.result_dir, 'val_auc.txt')
                np.savetxt(pred_path, prediction)
                np.savetxt(true_path, true)
                np.savetxt(valid_auc_path, np.array([best_valid_auc]))

                print(f"Best Validation AUC: {best_valid_auc}")

        #self.get_optimal_thresholds(true, prediction)

    def test_epochs(self, norm_dataloader=None):
        """
        Perform testing on the test dataset.

        This method evaluates the trained model on the test dataset and computes the test AUC score.
        It also saves the predictions and true labels for the test data.
        """

        if norm_dataloader is None:
            with tqdm(self.test_loader, unit="batch", disable=self.disable_tqdm) as bar3:
                test_auc, true, prediction = self.evaluate(bar3, name="Test")

            pred_path = os.path.join(self.result_dir, 'test_pred.txt')
            true_path = os.path.join(self.result_dir, 'test_true.txt')
            auc_path = os.path.join(self.result_dir, 'test_auc.txt')
            np.savetxt(pred_path, prediction)
            np.savetxt(true_path, true)
            np.savetxt(auc_path, np.array([test_auc]))
        else:
            with tqdm(norm_dataloader, unit="batch", disable=self.disable_tqdm) as bar3:
                test_auc, true, prediction = self.evaluate(bar3, name="Test")

            pred_path = os.path.join(self.result_dir, 'test_pred_norm.txt')
            true_path = os.path.join(self.result_dir, 'test_true_norm.txt')
            auc_path = os.path.join(self.result_dir, 'test_auc_norm.txt')
            np.savetxt(pred_path, prediction)
            np.savetxt(true_path, true)
            np.savetxt(auc_path, np.array([test_auc]))
            
        print(f"Best Test AUC: {test_auc}")

    def train(self, data_loader):
        """
        Train the model.

        This method performs the training of the model on the provided data loader.

        Parameters:
        - data_loader (torch.utils.data.DataLoader): The data loader for training data.

        """
        torch.autograd.set_detect_anomaly(True)
        # Set model to training mode
        self.model.train()

        # Set metrics
        total_loss = 0.0
        total = 0
        total_norm = 0
        # Train model
        #i = 0
        for batch in data_loader:
            # Move data to device
            if torch.backends.mps.is_available():
                data, target = batch["img"], batch["label"].float().to(self.device)
            else: 
                data, target = batch["img"], batch["label"].to(self.device)

            if self.softmax:
                target = target.long().squeeze()

            if self.which_model == "bcos-resnet":
                data = extend_channels(data).to(self.device)
            else:
                data = data.to(self.device)

            #for i in range(target.shape[0]):
            #    if target[i] == 1: 
             #       plt.imshow(data[i].squeeze(0), cmap="gray")
             #       plt.show()

            # Zero the parameter gradients
            self.optimizer.zero_grad()
            # Forward pass
            output = self.model(data)
            # Calculate loss
            if self.which_model == "calm":
                #print(f"data: {data}")
                # print model parameters
                #for name, param in self.model.named_parameters():
                    # check for exploding gradients 
                 #   if param.requires_grad:
                        #total_norm += param.data.norm(2).item() ** 2
                       # if torch.isnan(param.data).any():
                        #    print("INF!")
                         #   print(name, param.data)
                       # if torch.isinf(param.data).any():
                        #    print("INF!")
                          #  print(name, param.data)
                #total_norm = total_norm ** (1. / 2)

                #print(f"total norm: {total_norm}")
                        
                #print(f"output: {output['features']}")
                #print(f"target: {target}")
                #print(f"Not a Number in data: {torch.isnan(data).any()}")
                #print(f"Finity in data: {torch.isinf(data).any()}")
                features = output["features"] #torch.nan_to_num(output["features"], nan=0.5)
                #print(f"Not a Number in features: {torch.isnan(features).any()}")
                #print(f"Finity in features: {torch.isinf(features).any()}")
                loss = self.criterion(features, target)
                #print(f"loss: {loss}")
                #print("---"*5)
            else:
                if self.which_model == "cam":
                    output = output["logits"]
                loss = self.criterion(output, target)
            # Backward pass
            loss.backward()
            # Update weights
            self.optimizer.step()
            # Update Total Loss
            total_loss += loss.item() * self.batch_size
            total += self.batch_size
            data_loader.set_postfix(loss=total_loss / total)
            #if i == 10:
            #    break
            #i+=1
        # log metrics to wandb
        if self.use_wandb: 
            wandb.log({"Training Loss": total_loss / total})

    def evaluate(self, data_loader, name):
        """
        Evaluate the model.

        This method evaluates the performance of the model on the provided data loader.

        Parameters:
        - data_loader (torch.utils.data.DataLoader): The data loader for evaluation data.
        - name (str): The name of the evaluation set (e.g., "Validation", "Test").

        Returns:
        - auc (float): The Area Under the ROC Curve (AUC) score.
        - true (numpy.ndarray): The true labels of the evaluation set.
        - pred (numpy.ndarray): The predicted probabilities of the evaluation set.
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
        #i = 0
        with torch.no_grad():
            for batch in data_loader:
                # Move data to device
                if torch.backends.mps.is_available():
                    data, target = batch["img"], batch["label"].float().to(self.device)
                else: 
                    data, target = batch["img"], batch["label"].to(self.device)

                if self.softmax:
                    target = target.long().squeeze()

                if self.which_model == "bcos-resnet":
                    data = extend_channels(data).to(self.device)
                else:
                    data = data.to(self.device)

                # Forward pass
                output = self.model(data)

                # Calculate loss
                if self.which_model == "calm":
                    #print(f"data: {data}")
                    #print(f"output: {output['features']}")
                    #print(f"target: {target}")
                    features = output["features"] #torch.nan_to_num(output["features"], nan=0.5)
                    loss = self.criterion(features, target)
                    #print(f"loss: {loss}")
                else:
                    if self.which_model == "cam":
                        output = output["logits"]
                    loss = self.criterion(output, target)

                # Update Total Loss
                total_loss += loss.item() * self.batch_size
                total += self.batch_size
                data_loader.set_postfix(loss=total_loss / total)

                # Append predictions and targets
                if self.softmax:
                    if self.which_model == "calm":
                        probs = output["probs"] #torch.nan_to_num(output["probs"])
                        pred.append(probs.detach().cpu()[:, 1].unsqueeze(1))
                        true.append(target.detach().cpu().unsqueeze(1))
                    else:
                        pred.append(torch.softmax(output, dim=1).detach().cpu()[:, 1].unsqueeze(1))
                        true.append(target.detach().cpu().unsqueeze(1))
                else:
                    pred.append(torch.sigmoid(output).detach().cpu())
                    true.append(target.detach().cpu())

                #if i == 10:
                #    break
                #i+=1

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
        """
        Calculate evaluation metrics.

        This method calculates various evaluation metrics based on the predicted probabilities and true labels.

        Parameters:
        - predictions (torch.Tensor): Predicted probabilities.
        - true (torch.Tensor): True labels.

        Returns:
        - accuracy (float): Accuracy score.
        - precision (float): Precision score.
        - recall (float): Recall score.
        - f1 (float): F1 score.
        - conf_matrix (torch.Tensor): Confusion matrix.
        - auc (float): ROC AUC score.
        """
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
        """
        Calculate and save the optimal thresholds for classification.

        This method calculates the optimal threshold for each disease based on the true labels and predicted probabilities,
        and saves the thresholds to a file.

        Parameters:
        - true (torch.Tensor): True labels.
        - pred (torch.Tensor): Predicted probabilities.
        """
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

    def explanation_mode(self, model, active=True): #put in utils
        """
        Set the explanation mode for the model and its modules.

        This method enables or disables the explanation mode for the model and its modules.
        It iterates through all the modules of the model and checks if they have the "explanation_mode" method.
        If the method is found, it is called with the specified activation.

        Parameters:
        - model (torch.nn.Module): The model to set the explanation mode for.
        - active (bool): Flag indicating whether to activate or deactivate the explanation mode. Default is True.
        """
        for mod in model.modules():
            if hasattr(mod, "explanation_mode"):
                mod.explanation_mode(active)

    def create_random_model(self):
        """
        Create a random model by copying the original model and randomizing its weights.

        Note:
        - This method is assumed to be a method of a class (hence 'self' parameter).
        - The original model and the 'which_model' attribute should be defined in the class before calling this method.

        Returns:
        - None
        """
        if self.which_model == "calm":
            self.model_randomize = copy.deepcopy(self.model)
            self.layer_names = ["conv_last_attention", "layer4", "layer3", "layer2", "layer1", "conv1"]

        elif self.which_model == "cam":
            self.model_randomize = copy.deepcopy(self.model)
            self.layer_names = ["conv_last", "layer4", "layer3", "layer2", "layer1", "conv1"]

        elif self.which_model == "resnet" or self.which_model == "bagnet" or self.which_model == "bcos-resnet":
            self.model_randomize = copy.deepcopy(self.model)
            self.layer_names = ["fc", "layer4", "layer3", "layer2", "layer1", "conv1"]


    def set_explainer(self, which_explainer):
        """
        Set the explainer for generating visual explanations.

        This method initializes the explainers based on the specified explainer type.

        Parameters:
        - which_explainer (str): The type of explainer to set. Options: 'gradient_methods', 'cam_methods', 'perturbation_methods', 'contrastive', 'cam_methods_pp'.
        """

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
            
            self.random_explainers = [InputGradient_explainer,
                                        InputGradient_explainer,
                                        InputXGradient_explainer,
                                        GuidedBackprop_explainer, 
                                        LRP_explainer,
                                        IntegratedGradient_explainer,
                                        DeepLift_explainer,
                                        ]

        if which_explainer == 'cam_methods':
            self.explainers = [GCam_explainer(self.model, layer=self.model.layer4[-1]), #self.model.layer4[2].conv3
                                    GuidedGCam_explainer(self.model, layer=self.model.layer4[-1]),
                                    ]
            
            self.random_explainers = [GCam_explainer,
                                        GuidedGCam_explainer
                                        ]
            
        if which_explainer == 'cam_methods_pp':
            self.explainers = [GradCampp_explainer(self.model, layer="layer4"),
                               GuidedGCampp_explainer(self.model, layer="layer4"),
                                    ]
            
            self.random_explainers = [GradCampp_explainer,
                                        GuidedGCampp_explainer,
                                        ]
            
        if which_explainer == 'rise':
            self.explainers = [Rise_explainer(self.model, device=self.device)]
            self.random_explainers = [Rise_explainer]
            
        if which_explainer == "perturbation_methods":
            self.grid = create_grid()
            self.explainers = [Lime_explainer(self.model, "own", self.grid, device=self.device),
                                Occlusion_explainer(self.model),
                                ShapleyValues_explainer(self.model, "own", self.grid, device=self.device)
                                ]
            
            self.random_explainers = [Lime_explainer,
                                       Occlusion_explainer,
                                        ShapleyValues_explainer
                                        ]
            
        if which_explainer == "contrastive":
            self.explainers = [gif_explainer(self.model)]

        if which_explainer == "cam":
            self.explainers = [Cam_explainer(self.model)]
            self.random_explainers = [Cam_explainer]

        if which_explainer == "calm":
            self.explainers = [Calm_explainer(self.model)]
            self.random_explainers = [Calm_explainer]

        if which_explainer == "bcos-resnet":
            self.explainers = [BCOS_explainer(self.model)]
            self.random_explainers = [BCOS_explainer]

        if which_explainer == "bagnet":
            self.explainers = [BAGNET_explainer(self.model, 33, device=self.device)]
            self.random_explainers = [BAGNET_explainer]

    def attribution_samples(self, norm_dataloader):
        """
        Perform attribution analysis on a set of samples.

        Parameters:
            norm_dataloader (DataLoader): DataLoader for zero contaminated samples.

        Returns:
            None
        """
        replace_relu(self.model, 'model')
        self.model.eval()
        # Setup Dataloaders
        data_loader_cont = iter(self.test_loader)
        data_loader_norm = iter(norm_dataloader)

        flipped_samples = 0
        all_samples = 0
        positive_samples = 0
        negative_samples = 0

        with torch.no_grad():
            while True:
                try:
                    ######### Sampling Policy #########
                    spu_data = next(data_loader_cont)
                    norm_data = next(data_loader_norm)

                    if spu_data is None:
                        print("Spu Data is None")
                        break

                    all_samples += 1
                    if int(spu_data['label'].item()) == 1:
                        positive_samples += 1
                    else:
                        negative_samples += 1

                    while int(spu_data['label'].item()) != 0 & int(spu_data['contaim_label'].item()) != 1:
                        spu_data = next(data_loader_cont)
                        norm_data = next(data_loader_norm)
                        
                        all_samples += 1
                        if int(spu_data['label'].item()) == 1:
                            positive_samples += 1
                        else:
                            negative_samples += 1

                    spu_img = spu_data['img']
                    norm_img = norm_data['img']

                    if self.which_model == "bcos-resnet":
                        spu_img = extend_channels(spu_img).to(self.device)
                        norm_img = extend_channels(norm_img).to(self.device)
                    else:
                        spu_img = spu_img.to(self.device)
                        norm_img = norm_img.to(self.device)

                    logits_spu = self.model(spu_img)
                    logits_norm = self.model(norm_img)

                    if self.which_model == "cam":
                        logits_spu = logits_spu["logits"]
                        logits_norm = logits_norm["logits"]

                    if self.softmax:
                        if self.which_model == "calm":
                            spu_y_pred_output = logits_spu["probs"][:, 1] # Here logits_spu contains logits, probabilities and log probablities, so we index the probabilities (pretty much too lazy to rename logits_spu)
                            norm_y_pred_output = logits_norm["probs"][:, 1] # Here logits_spu contains logits, probabilities and log probablities, so we index the probabilities
                        else:
                            #spu_y_pred = torch.max(torch.softmax(logits_spu, dim=1),dim=1).indices.item()
                            #norm_y_pred = torch.max(torch.softmax(logits_norm, dim=1), dim=1).indices.item()
                            spu_y_pred_output = torch.softmax(logits_spu, dim=1)[:, 1]
                            norm_y_pred_output = torch.softmax(logits_norm, dim=1)[:, 1]
                    else:
                        spu_y_pred_output = torch.sigmoid(logits_spu)
                        norm_y_pred_output = torch.sigmoid(logits_norm)

                    if spu_y_pred_output.item() >= self.threshold.item():
                        spu_y_pred = 1
                    else:
                        spu_y_pred = 0

                    if norm_y_pred_output.item() >= self.threshold.item():
                        norm_y_pred = 1
                    else:
                        norm_y_pred = 0

                    #spu_y_pred = torch.sigmoid(self.model(spu_img)).round()
                    #norm_y_pred = torch.sigmoid(self.model(norm_img)).round()

                    if spu_y_pred == 1 and norm_y_pred==0:
                        flipped_samples += 1
                    #####################################
                except StopIteration:
                    break

        print("Number of Flipped Samples in Test: ", flipped_samples)
        print("Number of Positive Samples in Test: ", positive_samples)
        print("Number of Negative Samples in Test: ", negative_samples)
        print("Number of All Samples in Test: ", all_samples)

        path = os.path.join(self.result_dir, 'num_flipped_samples_test.txt')
        np.savetxt(path, np.array([flipped_samples]))

        path = os.path.join(self.result_dir, 'num_positive_samples_test.txt')
        np.savetxt(path, np.array([positive_samples]))

        path = os.path.join(self.result_dir, 'num_negative_samples_test.txt')
        np.savetxt(path, np.array([negative_samples]))

        path = os.path.join(self.result_dir, 'num_all_samples_test.txt')
        np.savetxt(path, np.array([all_samples]))
        
    def evaluate_attribution(self, num_samples, norm_dataloader, name, type, font_path, visual_threshold, randomize=False):
        """
        Evaluate attribution methods on a set of samples.

        Parameters:
            num_samples (int): Number of samples to evaluate.
            norm_dataloader (DataLoader): DataLoader for zero contaminated samples.
            name (str): Name of the evaluation method.
            type (str): Type of the Contamination.
            font_path (str): Path to the font file.

        Returns:
            None
        """
        # Setup Model 
        replace_relu(self.model, 'model')
        self.model.eval()
        self.model.zero_grad()

        model_dtd = copy.deepcopy(self.model)
        model_dtd.cpu()

        if randomize:
            #torch.manual_seed(30)
            self.create_random_model()

        if type == "tag":
            confounder = create_tag(font_path)   
            ratio =  0.00427734375 #0.01953125 #0.00427734375 # Equivalent to taking 438 pixels from 320x320 pixels 
            num_pixels_signal = 438 
        if type == "stripe":
            confounder = create_stripe()
            ratio = 0.03125 # Equivalent to taking 3200 pixels from 320x320 pixels
            num_pixels_signal = 3200
        if type == "dark":
            confounder = create_obstruction()
            ratio = 0.0765625 # Equivalent to taking 7840 pixels from 320x320 pixels
            num_pixels_signal = 7840

        if name == "gradient_methods" or name == "bcos-resnet" or name == "bagnet" or name == "rise":
            expanded_confounder = expanded_confounder_pixel(confounder)
        if name == "perturbation_methods":
            expanded_confounder = expanded_confounder_grid(type=type, size=16)
            if type == "tag":
                num_superpixels = 5
                num_pixels_super = 5*400
            if type == "stripe":
                num_superpixels = 40
                num_pixels_super = 40*400
            if type == "dark":
                num_superpixels = 27
                num_pixels_super = 27*400
        if name == "cam_methods" or name == "cam" or name == "calm" or name == "cam_methods_pp":
            expanded_confounder = expanded_confounder_grid(type=type, size=10)
            if type == "tag":
                num_superpixels = 8
                num_pixels_super = 8 * 1024
            if type == "stripe":
                num_superpixels = 20
                num_pixels_super = 20 * 1024
            if type == "dark":
                num_superpixels = 13
                num_pixels_super = 13 * 1024

        # Setup Metrics
        sensitivity_values = [[] for _ in range(len(self.explainers))] # Model
        target_sensitivity_values = [[] for _ in range(len(self.explainers))] # Model
        target_sensitivity_values_visual = [[] for _ in range(len(self.explainers))] # Model
        target_sensitivity_values_ssim_raw = [[] for _ in range(len(self.explainers))] # Model
        target_sensitivity_values_ssim = [[] for _ in range(len(self.explainers))] # Model
        flip_ratio_values = [[] for _ in range(len(self.explainers))] # Model
        complexity_values = [[] for _ in range(len(self.explainers))] # User
        compactness_values = [[] for _ in range(len(self.explainers))] # User
        sensitivity_values_user = [[] for _ in range(len(self.explainers))] # User

        if randomize:
            ncc_random_values = [[ [] for _ in range(len(self.layer_names)) ] for _ in range(len(self.explainers))] # Model
            ncc_random_values_ssim = [[ [] for _ in range(len(self.layer_names)) ] for _ in range(len(self.explainers))] # Model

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
            module_list = model_flattening(model_dtd)
            act_store_model = ActivationStoringNet(module_list)
            ##################################################
        elif name == "perturbation_methods":
            # For plotting
            figsize = (10, 10)
            colormap_spider = {'Lime': 'dodgerblue', 'Occlusion': 'gold', 'Shap': 'darkorange'} #'Occlusion': 'gold', 'Shap': 'darkorange'
        elif name == "cam_methods":
            colormap_spider = {'GradCam': 'dodgerblue', 'Guided GradCam': 'gold'}
            # For plotting
            figsize = (10, 10)
        elif name == "cam_methods_pp":
            colormap_spider = {'GradCam++': 'dodgerblue', 'Guided GradCam++': 'gold'}
            # For plotting
            figsize = (10, 10)
        elif name == "rise":
            colormap_spider = {'RISE': 'dodgerblue'}
            # For plotting
            figsize = (10, 10)            
        elif name == "cam":
            colormap_spider = {'Cam': 'dodgerblue'}
            # For plotting
            figsize = (10, 10)
        elif name == "calm":
            colormap_spider = {'Calm': 'dodgerblue'}
            # For plotting
            figsize = (10, 10)
        elif name == "bcos-resnet":
            colormap_spider = {'B-Cos': 'dodgerblue'}
            # For plotting
            figsize = (10, 10)
            self.explanation_mode(self.model, active=True)
        elif name == "bagnet":
            figsize = (10, 10)
            colormap_spider = {'Bagnet': 'dodgerblue'}


        # Setup Figure
        # 1. Feature Attribution Figure
        fig, axes = plt.subplots(nrows=len(self.explainers)+1, ncols=6, figsize=figsize)
        # 2. Mask Figure
        fig_mask, axes2 = plt.subplots(nrows=len(self.explainers)+1, ncols=6, figsize=figsize)
        # 3. Single Images Figure
        fig_single, axes3 = plt.subplots()
        # 4. Single Images Figure
        fig_single2, axes4 = plt.subplots()

        iterations = 0
        while iterations < num_samples:
            ######### Sampling Policy #########
            spu_data = next(data_loader_cont)
            norm_data = next(data_loader_norm)

            while int(spu_data['label'].item()) != 0 & int(spu_data['contaim_label'].item()) != 1:
                spu_data = next(data_loader_cont)
                norm_data = next(data_loader_norm)

            spu_img = spu_data['img'].to(self.device)
            norm_img = norm_data['img'].to(self.device)

            with torch.no_grad():
                if self.which_model == "bcos-resnet":
                    spu_img_ext = extend_channels(spu_img).to(self.device)
                    norm_img_ext = extend_channels(norm_img).to(self.device)

                    logits_spu = self.model(spu_img_ext)
                    logits_norm = self.model(norm_img_ext)
                else:
                    logits_spu = self.model(spu_img)
                    logits_norm = self.model(norm_img)

                    if self.which_model == "cam":
                        logits_spu = logits_spu["logits"]
                        logits_norm = logits_norm["logits"]

                if self.softmax:
                    target_label_spu = 1
                    target_label_norm = 0
                    target_label_spu_random = 1
                    num_output = 2
                    if self.which_model == "calm":
                        spu_y_pred_output = logits_spu["probs"][:, 1] # Here logits_spu contains logits, probabilities and log probablities, so we index the probabilities (pretty much too lazy to rename logits_spu)
                        norm_y_pred_output = logits_norm["probs"][:, 1] # Here logits_spu contains logits, probabilities and log probablities, so we index the probabilities
                        #print(logits_spu["probs"])
                    else:
                        #spu_y_pred = torch.max(torch.softmax(logits_spu, dim=1),dim=1).indices.item()
                        #norm_y_pred = torch.max(torch.softmax(logits_norm, dim=1), dim=1).indices.item()
                        spu_y_pred_output = torch.softmax(logits_spu, dim=1)[:, 1]
                        norm_y_pred_output = torch.softmax(logits_norm, dim=1)[:, 1]
                else:
                    target_label_spu = 0
                    target_label_norm = 0
                    target_label_spu_random = 0
                    num_output = 1

                    spu_y_pred_output = torch.sigmoid(logits_spu)
                    norm_y_pred_output = torch.sigmoid(logits_norm)

            if spu_y_pred_output.item() >= self.threshold.item():
                spu_y_pred = 1
            else:
                spu_y_pred = 0

            if norm_y_pred_output.item() >= self.threshold.item():
                norm_y_pred = 1
            else:
                norm_y_pred = 0

            if spu_y_pred == 1 and norm_y_pred==0:
                for l, explainer in enumerate(self.explainers):
                    ####### Get Attributions ########
                    if explainer.name == "DeepTaylor":
                        spu_attr = get_attribution_DTD(explainer, spu_img.cpu(), act_store_model, num_output)
                        norm_attr = get_attribution_DTD(explainer, norm_img.cpu(), act_store_model, num_output)
                    elif name == "bcos-resnet":
                        spu_attr = get_attribution(explainer, spu_img_ext, target_label_spu )
                        norm_attr = get_attribution(explainer, norm_img_ext, target_label_norm)
                        spu_attr = np.expand_dims(np.mean(spu_attr, axis=0), axis=0)
                        norm_attr = np.expand_dims(np.mean(norm_attr, axis=0), axis=0)
                    else:
                        spu_attr = get_attribution(explainer, spu_img, target_label_spu)
                        norm_attr = get_attribution(explainer, norm_img, target_label_norm)
                        
                    # Randomization process
                    if randomize:
                        self.create_random_model()
                        random_attr = []
                        if self.which_model == "resnet" or self.which_model == "bagnet":
                            for j in range(6):

                                if j == 0:
                                    self.model_randomize.fc.weight.detach().uniform_(-1,1)
                                    self.model_randomize.fc.bias.detach().uniform_(-1,1)

                                if j == 1:
                                    for h in range(3):
                                        self.model_randomize.layer4[h].conv1.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer4[h].bn1.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer4[h].conv2.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer4[h].bn2.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer4[h].conv3.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer4[h].bn3.weight.detach().uniform_(-1,1)
                                        if h == 0:
                                            self.model_randomize.layer4[h].downsample[0].weight.detach().uniform_(-1,1)
                                            #self.model_randomize.layer4[h].downsample[1].weight.detach().uniform_(-1,1)   

                                if j == 2:
                                    for h in range(6):
                                        self.model_randomize.layer3[h].conv1.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer3[h].bn1.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer3[h].conv2.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer3[h].bn2.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer3[h].conv3.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer3[h].bn3.weight.detach().uniform_(-1,1)
                                        if h == 0:
                                            self.model_randomize.layer3[h].downsample[0].weight.detach().uniform_(-1,1)
                                            #self.model_randomize.layer3[h].downsample[1].weight.detach().uniform_(-1,1)    

                                if j == 3:
                                    for h in range(4):
                                        self.model_randomize.layer2[h].conv1.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer2[h].bn1.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer2[h].conv2.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer2[h].bn2.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer2[h].conv3.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer2[h].bn3.weight.detach().uniform_(-1,1)
                                        if h == 0:
                                            self.model_randomize.layer2[h].downsample[0].weight.detach().uniform_(-1,1)
                                            #self.model_randomize.layer2[h].downsample[1].weight.detach().uniform_(-1,1)    

                                if j == 4:
                                    for h in range(3):
                                        self.model_randomize.layer1[h].conv1.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer1[h].bn1.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer1[h].conv2.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer1[h].bn2.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer1[h].conv3.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer1[h].bn3.weight.detach().uniform_(-1,1)
                                        if h == 0:
                                            self.model_randomize.layer1[h].downsample[0].weight.detach().uniform_(-1,1)
                                            #self.model_randomize.layer1[h].downsample[1].weight.detach().uniform_(-1,1)   

                                if j == 5:
                                    self.model_randomize.conv1.weight.detach().uniform_(-1,1)
                                    #self.model_randomize.bn1.weight.detach().uniform_(-1,1)

                                self.model_randomize.eval()
                                self.model_randomize.zero_grad()

                                if explainer.name == "DeepTaylor":
                                    model_dtd_random = copy.deepcopy(self.model_randomize)
                                    model_dtd_random.cpu()  
                                    module_list_random = model_flattening(model_dtd_random)
                                    act_store_model_random = ActivationStoringNet(module_list_random)
                                    spu_attr_random = get_attribution_DTD(explainer, spu_img.cpu(), act_store_model_random, num_output)
                                else:
                                    if explainer.name == "SmoothGrad":
                                        explainer_random = self.random_explainers[l](self.model_randomize, noise=True, nt_samples=10, nt_type="smoothgrad")
                                    elif explainer.name == "Lime":
                                        explainer_random = self.random_explainers[l](self.model_randomize, "own", self.grid, device=self.device)
                                    elif explainer.name == "Shap":
                                        explainer_random = self.random_explainers[l](self.model_randomize, "own", self.grid, device=self.device)
                                    elif self.which_model == "bagnet":
                                        explainer_random = self.random_explainers[l](self.model_randomize, 33, device=self.device)
                                    elif name == "cam_methods":
                                        explainer_random = self.random_explainers[l](self.model_randomize, layer=self.model_randomize.layer4[-1])
                                    elif name == "cam_methods_pp":
                                        explainer_random = self.random_explainers[l](self.model_randomize, layer="layer4")
                                    elif name == "rise":
                                        explainer_random = self.random_explainers[l](self.model_randomize, device=self.device)
                                    else:
                                        explainer_random = self.random_explainers[l](self.model_randomize)

                                    spu_attr_random = get_attribution(explainer_random, spu_img, target_label_spu_random)

                                    if explainer.name == "LRP" or explainer.name == "Guided GradCam" or explainer.name == "Guided GradCam++" or explainer.name == "GradCam++":
                                        # The randomized model for LRP has an underflow as well as overflow, so we handle the NaNs and Infs
                                        spu_attr_random[np.isnan(spu_attr_random)] = 0
                                        spu_attr_random[np.isinf(spu_attr_random)] = np.finfo(np.float32).max
                                        spu_attr_random[np.isneginf(spu_attr_random)] = np.finfo(np.float32).min

                                
                                #if name == "cam_methods_pp":
                                #    explainer_random.resnet_gradcampp.target_layer.remove()
                                 #   del explainer_random.resnet_gradcampp
                                del explainer_random
                                random_attr.append(spu_attr_random)

                        elif self.which_model == "bcos-resnet":
                            for j in range(6):

                                if j == 0:
                                    self.model_randomize.fc.linear.weight.detach().uniform_(-1,1)

                                if j == 1:
                                    for h in range(3):
                                        self.model_randomize.layer4[h].conv1.linear.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer4[h].conv2.linear.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer4[h].conv3.linear.weight.detach().uniform_(-1,1)
                                        if h == 0:
                                            self.model_randomize.layer4[h].downsample[0].linear.weight.detach().uniform_(-1,1)

                                if j == 2:
                                    for h in range(6):
                                        self.model_randomize.layer3[h].conv1.linear.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer3[h].conv2.linear.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer3[h].conv3.linear.weight.detach().uniform_(-1,1)
                                        if h == 0:
                                            self.model_randomize.layer3[h].downsample[0].linear.weight.detach().uniform_(-1,1)

                                if j == 3:
                                    for h in range(4):
                                        self.model_randomize.layer2[h].conv1.linear.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer2[h].conv2.linear.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer2[h].conv3.linear.weight.detach().uniform_(-1,1)
                                        if h == 0:
                                            self.model_randomize.layer2[h].downsample[0].linear.weight.detach().uniform_(-1,1)

                                if j == 4:
                                    for h in range(3):
                                        self.model_randomize.layer1[h].conv1.linear.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer1[h].conv2.linear.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer1[h].conv3.linear.weight.detach().uniform_(-1,1)
                                        if h == 0:
                                            self.model_randomize.layer1[h].downsample[0].linear.weight.detach().uniform_(-1,1)

                                if j == 5:
                                    self.model_randomize.conv1.linear.weight.detach().uniform_(-1,1)

                                self.explanation_mode(self.model_randomize, active=True)
                                explainer_random = self.random_explainers[l](self.model_randomize)
                                spu_attr_random = get_attribution(explainer_random, spu_img_ext, target_label_spu_random)
                                spu_attr_random = np.expand_dims(np.mean(spu_attr_random, axis=0), axis=0)
                                random_attr.append(spu_attr_random)

                        elif self.which_model == "cam":
                            for j in range(6):

                                if j == 0:
                                    self.model_randomize.conv_last.weight.detach().uniform_(-1,1)

                                if j == 1:
                                    for h in range(3):
                                        self.model_randomize.layer4[h].conv1.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer4[h].bn1.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer4[h].conv2.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer4[h].bn2.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer4[h].conv3.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer4[h].bn3.weight.detach().uniform_(-1,1)
                                        if h == 0:
                                            self.model_randomize.layer4[h].downsample[0].weight.detach().uniform_(-1,1)
                                            #self.model_randomize.layer4[h].downsample[1].weight.detach().uniform_(-1,1)   

                                if j == 2:
                                    for h in range(6):
                                        self.model_randomize.layer3[h].conv1.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer3[h].bn1.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer3[h].conv2.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer3[h].bn2.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer3[h].conv3.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer3[h].bn3.weight.detach().uniform_(-1,1)
                                        if h == 0:
                                            self.model_randomize.layer3[h].downsample[0].weight.detach().uniform_(-1,1)
                                            #self.model_randomize.layer3[h].downsample[1].weight.detach().uniform_(-1,1)    

                                if j == 3:
                                    for h in range(4):
                                        self.model_randomize.layer2[h].conv1.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer2[h].bn1.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer2[h].conv2.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer2[h].bn2.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer2[h].conv3.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer2[h].bn3.weight.detach().uniform_(-1,1)
                                        if h == 0:
                                            self.model_randomize.layer2[h].downsample[0].weight.detach().uniform_(-1,1)
                                            #self.model_randomize.layer2[h].downsample[1].weight.detach().uniform_(-1,1)    

                                if j == 4:
                                    for h in range(3):
                                        self.model_randomize.layer1[h].conv1.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer1[h].bn1.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer1[h].conv2.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer1[h].bn2.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer1[h].conv3.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer1[h].bn3.weight.detach().uniform_(-1,1)
                                        if h == 0:
                                            self.model_randomize.layer1[h].downsample[0].weight.detach().uniform_(-1,1)
                                            #self.model_randomize.layer1[h].downsample[1].weight.detach().uniform_(-1,1)   

                                if j == 5:
                                    self.model_randomize.conv1.weight.detach().uniform_(-1,1)
                                    #self.model_randomize.bn1.weight.detach().uniform_(-1,1)

                                self.model_randomize.eval()
                                self.model_randomize.zero_grad()

                                explainer_random = self.random_explainers[l](self.model_randomize)
                                spu_attr_random = get_attribution(explainer_random, spu_img, target_label_spu_random)
                                random_attr.append(spu_attr_random)

                        elif self.which_model == "calm":
                            for j in range(6):

                                if j == 0:
                                    self.model_randomize.conv_last.weight.detach().uniform_(-1,1)
                                    self.model_randomize.attention[0].weight.detach().uniform_(-1,1)

                                if j == 1: 
                                    for h in range(3):
                                        self.model_randomize.layer4[h].conv1.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer4[h].bn1.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer4[h].conv2.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer4[h].bn2.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer4[h].conv3.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer4[h].bn3.weight.detach().uniform_(-1,1)
                                        if h == 0:
                                            self.model_randomize.layer4[h].downsample[0].weight.detach().uniform_(-1,1)
                                            #self.model_randomize.layer4[h].downsample[1].weight.detach().uniform_(-1,1)   

                                if j == 2:
                                    for h in range(6):
                                        self.model_randomize.layer3[h].conv1.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer3[h].bn1.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer3[h].conv2.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer3[h].bn2.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer3[h].conv3.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer3[h].bn3.weight.detach().uniform_(-1,1)
                                        if h == 0:
                                            self.model_randomize.layer3[h].downsample[0].weight.detach().uniform_(-1,1)
                                            #self.model_randomize.layer3[h].downsample[1].weight.detach().uniform_(-1,1)    

                                if j == 3:
                                    for h in range(4):
                                        self.model_randomize.layer2[h].conv1.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer2[h].bn1.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer2[h].conv2.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer2[h].bn2.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer2[h].conv3.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer2[h].bn3.weight.detach().uniform_(-1,1)
                                        if h == 0:
                                            self.model_randomize.layer2[h].downsample[0].weight.detach().uniform_(-1,1)
                                            #self.model_randomize.layer2[h].downsample[1].weight.detach().uniform_(-1,1)    

                                if j == 4:
                                    for h in range(3):
                                        self.model_randomize.layer1[h].conv1.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer1[h].bn1.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer1[h].conv2.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer1[h].bn2.weight.detach().uniform_(-1,1)
                                        self.model_randomize.layer1[h].conv3.weight.detach().uniform_(-1,1)
                                        #self.model_randomize.layer1[h].bn3.weight.detach().uniform_(-1,1)
                                        if h == 0:
                                            self.model_randomize.layer1[h].downsample[0].weight.detach().uniform_(-1,1)
                                            #self.model_randomize.layer1[h].downsample[1].weight.detach().uniform_(-1,1)   

                                if j == 5:
                                    self.model_randomize.conv1.weight.detach().uniform_(-1,1)
                                    #self.model_randomize.bn1.weight.detach().uniform_(-1,1)

                                self.model_randomize.eval()
                                self.model_randomize.zero_grad()

                                explainer_random = self.random_explainers[l](self.model_randomize)
                                spu_attr_random = get_attribution(explainer_random, spu_img, target_label_spu_random)

                                # The randomized model for LRP has an underflow as well as overflow, so we handle the NaNs and Infs
                                spu_attr_random[np.isnan(spu_attr_random)] = 0
                                spu_attr_random[np.isinf(spu_attr_random)] = np.finfo(np.float32).max
                                spu_attr_random[np.isneginf(spu_attr_random)] = np.finfo(np.float32).min

                                random_attr.append(spu_attr_random)

                        del self.model_randomize


                    #########################################
                    if name == "gradient_methods" or name == "bcos-resnet": 
                        spu_attr_sign = np.abs(spu_attr)
                        norm_attr_sign = np.abs(norm_attr)
                        if randomize:
                            for a in range(len(random_attr)):
                                random_attr[a] = np.abs(random_attr[a])
                            #spu_attr_random_sign = np.abs(spu_attr_random)
                    elif name == "perturbation_methods" or name == "cam_methods" or name == "cam" or name=="calm" or name == "bagnet" or name == "cam_methods_pp" or name == "rise":
                        spu_attr_sign = np.clip(spu_attr, 0, None)
                        norm_attr_sign = np.clip(norm_attr, 0, None)
                        if randomize:
                            for a in range(len(random_attr)):
                                random_attr[a] = np.clip(random_attr[a], 0, None)
                            #spu_attr_random_sign = np.clip(spu_attr_random, 0, None)
                    ######## Create Visual and Masks ########
                    if name == "gradient_methods" or name == "bcos-resnet":
                        spu_attr_visible = create_visual(spu_attr_sign.squeeze(0), clip=99.0, smooth=5.0)
                        norm_attr_visible = create_visual(norm_attr_sign.squeeze(0), clip=99.0, smooth=5.0)
                        if randomize:
                            for a in range(len(random_attr)):
                                random_attr[a] = create_visual(random_attr[a].squeeze(0), clip=99.0, smooth=5.0)
                        sparse_mask = create_sparse_mask(spu_attr_sign, cutoff = num_pixels_signal)
                    elif name == "bagnet":
                        spu_attr_visible = create_visual(spu_attr_sign.squeeze(0), clip=99.0, smooth=None)
                        norm_attr_visible = create_visual(norm_attr_sign.squeeze(0), clip=99.0, smooth=None)
                        if randomize:
                            for a in range(len(random_attr)):
                                random_attr[a] = create_visual(random_attr[a].squeeze(0), clip=99.0, smooth=None)
                        sparse_mask = create_sparse_mask(spu_attr_sign, cutoff = num_pixels_signal)
                    elif name == "perturbation_methods":
                        spu_attr_visible = create_visual(spu_attr_sign.squeeze(0), clip=None, smooth=None)
                        norm_attr_visible = create_visual(norm_attr_sign.squeeze(0), clip=None, smooth=None)
                        if randomize:
                            for a in range(len(random_attr)):
                                random_attr[a] = create_visual(random_attr[a].squeeze(0), clip=None, smooth=None)
                        sparse_mask = create_sparse_mask(spu_attr_sign, cutoff = num_pixels_super) #create_calibrated_sparse_mask(spu_attr_sign, num_superpixels=num_superpixels-1)
                    elif name == "rise":
                        spu_attr_visible = create_visual(spu_attr_sign.squeeze(0), clip=None, smooth=None)
                        norm_attr_visible = create_visual(norm_attr_sign.squeeze(0), clip=None, smooth=None)
                        if randomize:
                            for a in range(len(random_attr)):
                                random_attr[a] = create_visual(random_attr[a].squeeze(0), clip=None, smooth=None)
                        sparse_mask = create_sparse_mask(spu_attr_sign, cutoff = num_pixels_signal)
                        #sparse_mask = create_sparse_mask(spu_attr_sign, cutoff = num_pixels_super)
                    elif explainer.name == "Guided GradCam" or explainer.name == "Guided GradCam++":
                        spu_attr_visible = create_visual(spu_attr_sign.squeeze(0), clip=99.0, smooth=5.0)
                        norm_attr_visible = create_visual(norm_attr_sign.squeeze(0), clip=99.0, smooth=5.0)
                        if randomize:
                            for a in range(len(random_attr)):
                                random_attr[a] = create_visual(random_attr[a].squeeze(0), clip=99.0, smooth=5.0)
                        sparse_mask = create_sparse_mask(spu_attr_sign, cutoff = num_pixels_signal)
                    elif name == "cam_methods" or name == "cam" or name == "cam_methods_pp" or name == "calm":
                        spu_attr_visible = create_visual(spu_attr_sign.squeeze(0), clip=None, smooth=None)
                        #spu_attr_visible -= np.min(spu_attr_visible)
                        #spu_attr_visible /= np.max(spu_attr_visible)
                        norm_attr_visible = create_visual(norm_attr_sign.squeeze(0), clip=None, smooth=None)
                        if randomize:
                            for a in range(len(random_attr)):
                                random_attr[a] = create_visual(random_attr[a].squeeze(0), clip=None, smooth=None)
                        sparse_mask = create_sparse_mask(spu_attr_sign, cutoff = num_pixels_super) #create_calibrated_sparse_mask(spu_attr_sign, num_superpixels=num_superpixels-1)

                    visible_mask = create_visible_mask(spu_attr_visible, threshold=visual_threshold)
                    #########################################

                    ######## Plot Images #########
                    if iterations < 3: 
                        axes3.imshow(spu_img.detach().cpu().squeeze(0).squeeze(0), alpha=1, cmap="gray")
                        axes3.imshow(spu_attr_visible, 
                                vmin=-1 , vmax=1,
                                cmap=LinearSegmentedColormap.from_list("redwhiteblue", ["#ef8a62", "#f7f7f7", "#67a9cf"]),
                                alpha=0.8
                                )
                        axes3.set_xticks([])
                        axes3.set_yticks([])
                        fig_single.savefig(os.path.join(self.output_dir, f'{explainer.name}_{type}_{iterations}.png'), bbox_inches='tight')

                        axes4.imshow(norm_img.detach().cpu().squeeze(0).squeeze(0), alpha=1, cmap="gray")
                        axes4.imshow(norm_attr_visible, 
                                vmin=-1, vmax=1, 
                                cmap=LinearSegmentedColormap.from_list("redwhiteblue", ["#ef8a62", "#f7f7f7", "#67a9cf"]),
                                alpha=0.8
                                )
                        axes4.set_xticks([])
                        axes4.set_yticks([])
                        fig_single2.savefig(os.path.join(self.output_dir, f'{explainer.name}_{type}_{iterations}_norm.png'), bbox_inches='tight')

                        # 4. Single Images Figure
                        if randomize:
                            fig_single_random, axes5 = plt.subplots()
                            for a in range(len(random_attr)):
                                axes5.imshow(spu_img.detach().cpu().squeeze(0).squeeze(0), alpha=1, cmap="gray")
                                axes5.imshow(random_attr[a], 
                                        vmin=-1, vmax=1, 
                                        cmap=LinearSegmentedColormap.from_list("redwhiteblue", ["#ef8a62", "#f7f7f7", "#67a9cf"]),
                                        alpha=0.8
                                        )
                                axes5.set_xticks([])
                                axes5.set_yticks([])
                                fig_single_random.savefig(os.path.join(self.output_dir, f'{explainer.name}_{type}_{iterations}_random_{self.layer_names[a]}.png'), bbox_inches='tight')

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
                    #if explainer.name == "LRP": #Values too large for NCC
                    #    target_sensitivity_values[l].append(ncc(normalize(spu_attr), normalize(norm_attr)))
                    #else:
                    target_sensitivity_values[l].append(ncc(spu_attr, norm_attr))
                    target_sensitivity_values_visual[l].append(ncc(spu_attr_visible, norm_attr_visible))
                    target_sensitivity_values_ssim_raw[l].append(ssim(spu_attr.squeeze(0), norm_attr.squeeze(0), data_range=2))
                    target_sensitivity_values_ssim[l].append(ssim(spu_attr_visible, norm_attr_visible, data_range=1))
                    # Flip Ratio
                    if self.which_model == "bcos-resnet":
                        flip_ratio_values[l].append(flip_ratio(spu_img_ext, norm_img_ext, self.model, torch.from_numpy(sparse_mask).to(self.device),
                                                            self.threshold, self.softmax, self.which_model)) 
                    else:
                        flip_ratio_values[l].append(flip_ratio(spu_img, norm_img, self.model, torch.from_numpy(sparse_mask).to(self.device),
                                                            self.threshold, self.softmax, self.which_model))
                        
                    if randomize: 
                        # Model randomization
                        #if explainer.name == "LRP": #Values too large for NCC
                        #    ncc_random_values[l].append(ncc(normalize(spu_attr), normalize(spu_attr_random)))
                            #ncc_random_values[l].append(ncc(spu_attr, spu_attr_random))
                        #else:

                        for a in range(len(random_attr)):
                            if explainer.name == "LRP" or explainer.name == "Guided GradCam" or explainer.name == "Calm":
                                # The randomized model for LRP has an underflow as well as overflow, so we handle the NaNs and Infs
                                random_attr[a][np.isnan(random_attr[a])] = 0
                                random_attr[a][np.isinf(random_attr[a])] = np.finfo(np.float32).max
                                random_attr[a][np.isneginf(random_attr[a])] = np.finfo(np.float32).min

                            if np.isnan(random_attr[a]).any():
                                print(f"NaNs in random_attr for {explainer.name} and layer {self.layer_names[a]}")
                            if np.isinf(random_attr[a]).any():
                                print(f"Infs in random_attr for {explainer.name} and layer {self.layer_names[a]}")

                            ncc_random = ncc(spu_attr_visible, random_attr[a])
                            ncc_random_values[l][a].append(ncc_random)
                            #print(f"NCC: Name: {explainer.name}, Layer {self.layer_names[a]}: {ncc_random}")

                            ssim_random = ssim(spu_attr_visible, random_attr[a], data_range=1)
                            ncc_random_values_ssim[l][a].append(ssim_random)
                            #print(f"SSIM: Name: {explainer.name}, Layer {self.layer_names[a]}: {ssim_random}")
                        #ncc_random_values[l].append(ncc(spu_attr, spu_attr_random))

                    # Complexity
                    complexity_values[l].append(complexity(spu_attr_visible))
                    # Compactness
                    compactness_values[l].append(compactness(visible_mask, expanded_confounder))
                    #########################################
                print(iterations)
                iterations += 1

        ####### Take Mean of all Metrics ########
        mean_sensitivity = np.mean(np.asarray(sensitivity_values), axis=1) 

        mean_ncc = 1-(np.mean( ((np.asarray(target_sensitivity_values)+1) / 2), axis=1))
        mean_ncc_original = np.mean(np.asarray(target_sensitivity_values), axis=1)

        mean_ncc_visual = 1-np.mean( np.asarray(target_sensitivity_values_visual), axis=1 )
        mean_ncc_original_visual = np.mean(np.asarray(target_sensitivity_values_visual), axis=1)
        
        mean_flip_ratio = np.mean((np.asarray(flip_ratio_values)-1)*-1, axis=1)
        mean_complexity = np.mean(np.asarray(complexity_values), axis=1)
        mean_compactness = np.mean(np.asarray(compactness_values), axis=1)
        mean_sensitivity_user = np.mean(np.asarray(sensitivity_values_user), axis=1)

        mean_ssim_raw = np.mean(np.asarray(target_sensitivity_values_ssim_raw), axis=1)
        mean_ssim = np.mean(np.asarray(target_sensitivity_values_ssim), axis=1)

        if randomize:
            mean_ncc_random = 1-np.mean(np.abs(np.asarray(ncc_random_values)), axis=2)
            mean_ncc_random_original = np.mean(np.abs(np.asarray(ncc_random_values)), axis=2)
            mean_random_ssim = np.mean(np.asarray(ncc_random_values_ssim), axis=2)
        #########################################

        ###########  LOGGING  ###########
        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, f'attribution_maps_{name}.png'))

        fig_mask.tight_layout()
        fig_mask.savefig(os.path.join(self.output_dir, f'masks_{name}.png'))

        names = [explainer.name for explainer in self.explainers]   
        path = os.path.join(self.result_dir, name+'_names.txt')
        np.savetxt(path, names, fmt="%s")
        path = os.path.join(self.result_dir, name+'_faithful_model.txt')
        np.savetxt(path, mean_flip_ratio)
        path = os.path.join(self.result_dir, name+'_complete_model.txt')
        np.savetxt(path, mean_sensitivity)

        path = os.path.join(self.result_dir, name+'_contrastive_model.txt')
        np.savetxt(path, mean_ncc)
        path = os.path.join(self.result_dir, name+'_contrative_model_original.txt')
        np.savetxt(path, mean_ncc_original)

        path = os.path.join(self.result_dir, name+'_contrastive_model_visual.txt')
        np.savetxt(path, mean_ncc_visual)
        path = os.path.join(self.result_dir, name+'_contrative_model_original_visual.txt')
        np.savetxt(path, mean_ncc_original_visual)

        path = os.path.join(self.result_dir, name+'_contrastive_model_ssim_raw.txt')
        np.savetxt(path, mean_ssim_raw)
        path = os.path.join(self.result_dir, name+'_contrastive_model_ssim.txt')
        np.savetxt(path, mean_ssim)

        path = os.path.join(self.result_dir, name+'_complete_user.txt')
        np.savetxt(path, mean_sensitivity_user)
        path = os.path.join(self.result_dir, name+'_complex_user.txt')
        np.savetxt(path, mean_complexity)
        path = os.path.join(self.result_dir, name+'_compact_user.txt')
        np.savetxt(path, mean_compactness)

        if randomize:
            path = os.path.join(self.result_dir, name+'_dependent_model.txt')
            np.savetxt(path, mean_ncc_random)
            path = os.path.join(self.result_dir, name+'_dependent_model_original.txt')
            np.savetxt(path, mean_ncc_random_original)
            path = os.path.join(self.result_dir, name+'_dependent_model_ssim.txt')
            np.savetxt(path, mean_random_ssim)

        ####### Spider Plot ########
        r = []
        for i in range(len(self.explainers)):
            r.append(mean_flip_ratio[i].item())
            r.append(mean_ncc[i].item())
            r.append(mean_compactness[i].item())
            r.append(mean_complexity[i].item())
            r.append(mean_sensitivity_user[i].item())
            if randomize:
                r.append(np.mean(mean_ncc_random[i]).item())
            else:
                r.append(0)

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
        
        fig_spider.update_layout(polar=dict(radialaxis_angle=-45))
        
        fig_spider.write_image(os.path.join(self.output_dir, f'spiderplot_{name}.png'))
        #########################################

        if self.use_wandb:
            wandb.log({name+"_attributions": fig})
            wandb.log({name+"_masks": fig_mask})
            wandb.log({name+"_spiderplot": fig_spider})
        #########################################


    def create_images(self, num_samples, norm_dataloader, name, type, font_path, visual_threshold):
        """
        Evaluate attribution methods on a set of samples.

        Parameters:
            num_samples (int): Number of samples to evaluate.
            norm_dataloader (DataLoader): DataLoader for zero contaminated samples.
            name (str): Name of the evaluation method.
            type (str): Type of the Contamination.
            font_path (str): Path to the font file.

        Returns:
            None
        """
        if not os.path.exists(self.image_dir):
            os.makedirs(self.image_dir)

        # Setup Model 
        replace_relu(self.model, 'model')
        self.model.eval()
        self.model.zero_grad()

        model_dtd = copy.deepcopy(self.model)
        model_dtd.cpu()

        if type == "tag":
            confounder = create_tag(font_path)   
            ratio =  0.00427734375 #0.01953125 #0.00427734375 # Equivalent to taking 438 pixels from 320x320 pixels 
            num_pixels_signal = 438 
        if type == "stripe":
            confounder = create_stripe()
            ratio = 0.03125 # Equivalent to taking 3200 pixels from 320x320 pixels
            num_pixels_signal = 3200
        if type == "dark":
            confounder = create_obstruction()
            ratio = 0.0765625 # Equivalent to taking 7840 pixels from 320x320 pixels
            num_pixels_signal = 7840

        if name == "gradient_methods" or name == "bcos-resnet" or name == "bagnet" or name == "rise":
            expanded_confounder = expanded_confounder_pixel(confounder)
        if name == "perturbation_methods":
            expanded_confounder = expanded_confounder_grid(type=type, size=16)
            if type == "tag":
                num_superpixels = 5
                num_pixels_super = 5*400
            if type == "stripe":
                num_superpixels = 40
                num_pixels_super = 40*400
            if type == "dark":
                num_superpixels = 27
                num_pixels_super = 27*400
        if name == "cam_methods" or name == "cam" or name == "calm" or name == "cam_methods_pp":
            expanded_confounder = expanded_confounder_grid(type=type, size=10)
            if type == "tag":
                num_superpixels = 8
                num_pixels_super = 8 * 1024
            if type == "stripe":
                num_superpixels = 20
                num_pixels_super = 20 * 1024
            if type == "dark":
                num_superpixels = 13
                num_pixels_super = 13 * 1024

        # Setup Dataloaders
        data_loader_cont = iter(self.test_loader)
        data_loader_norm = iter(norm_dataloader)

        if name == "gradient_methods":
            ########## For DeepTaylor Decomposition ##########
            module_list = model_flattening(model_dtd)
            act_store_model = ActivationStoringNet(module_list)
            ##################################################
        elif name == "bcos-resnet":
            self.explanation_mode(self.model, active=True)

        fig_single, axes1 = plt.subplots() # overlaped img and attr positive
        fig_single2, axes2 = plt.subplots() # overlaped img and attr negative

        iterations = 0
        while iterations < num_samples:
            ######### Sampling Policy #########
            spu_data = next(data_loader_cont)
            norm_data = next(data_loader_norm)

            while int(spu_data['label'].item()) != 0 & int(spu_data['contaim_label'].item()) != 1:
                spu_data = next(data_loader_cont)
                norm_data = next(data_loader_norm)

            spu_img = spu_data['img'].to(self.device)
            norm_img = norm_data['img'].to(self.device)

            with torch.no_grad():
                if self.which_model == "bcos-resnet":
                    spu_img_ext = extend_channels(spu_img).to(self.device)
                    norm_img_ext = extend_channels(norm_img).to(self.device)

                    logits_spu = self.model(spu_img_ext)
                    logits_norm = self.model(norm_img_ext)
                else:
                    logits_spu = self.model(spu_img)
                    logits_norm = self.model(norm_img)

                    if self.which_model == "cam":
                        logits_spu = logits_spu["logits"]
                        logits_norm = logits_norm["logits"]

                if self.softmax:
                    target_label_spu = 1
                    target_label_norm = 0
                    target_label_spu_random = 1
                    num_output = 2
                    if self.which_model == "calm":
                        spu_y_pred_output = logits_spu["probs"][:, 1] # Here logits_spu contains logits, probabilities and log probablities, so we index the probabilities (pretty much too lazy to rename logits_spu)
                        norm_y_pred_output = logits_norm["probs"][:, 1] # Here logits_spu contains logits, probabilities and log probablities, so we index the probabilities
                    else:
                        #spu_y_pred = torch.max(torch.softmax(logits_spu, dim=1),dim=1).indices.item()
                        #norm_y_pred = torch.max(torch.softmax(logits_norm, dim=1), dim=1).indices.item()
                        spu_y_pred_output = torch.softmax(logits_spu, dim=1)[:, 1]
                        norm_y_pred_output = torch.softmax(logits_norm, dim=1)[:, 1]
                else:
                    target_label_spu = 0
                    target_label_norm = 0
                    target_label_spu_random = 0
                    num_output = 1

                    spu_y_pred_output = torch.sigmoid(logits_spu)
                    norm_y_pred_output = torch.sigmoid(logits_norm)

            if spu_y_pred_output.item() >= self.threshold.item():
                spu_y_pred = 1
            else:
                spu_y_pred = 0

            if norm_y_pred_output.item() >= self.threshold.item():
                norm_y_pred = 1
            else:
                norm_y_pred = 0

            if spu_y_pred == 1 and norm_y_pred==0:
                for l, explainer in enumerate(self.explainers):
                    directory = os.path.join(self.image_dir, explainer.name)
                    if not os.path.exists(directory):
                        os.makedirs(directory)
                    ####### Get Attributions ########
                    if explainer.name == "DeepTaylor":
                        spu_attr = get_attribution_DTD(explainer, spu_img.cpu(), act_store_model, num_output)
                        norm_attr = get_attribution_DTD(explainer, norm_img.cpu(), act_store_model, num_output)
                    elif name == "bcos-resnet":
                        spu_attr = get_attribution(explainer, spu_img_ext, target_label_spu )
                        norm_attr = get_attribution(explainer, norm_img_ext, target_label_norm)
                        spu_attr = np.expand_dims(np.mean(spu_attr, axis=0), axis=0)
                        norm_attr = np.expand_dims(np.mean(norm_attr, axis=0), axis=0)
                    else:
                        spu_attr = get_attribution(explainer, spu_img, target_label_spu)
                        norm_attr = get_attribution(explainer, norm_img, target_label_norm)
                        
                    #########################################
                    if name == "gradient_methods" or name == "bcos-resnet": 
                        spu_attr_sign = np.abs(spu_attr)
                        norm_attr_sign = np.abs(norm_attr)
                    elif name == "perturbation_methods" or name == "cam_methods" or name == "cam" or name=="calm" or name == "bagnet" or name == "cam_methods_pp" or name == "rise":
                        spu_attr_sign = np.clip(spu_attr, 0, None)
                        norm_attr_sign = np.clip(norm_attr, 0, None)
                    ######## Create Visual and Masks ########
                    if name == "gradient_methods" or name == "bcos-resnet":
                        spu_attr_visible = create_visual(spu_attr_sign.squeeze(0), clip=99.0, smooth=5.0)
                        norm_attr_visible = create_visual(norm_attr_sign.squeeze(0), clip=99.0, smooth=5.0)
                        sparse_mask = create_sparse_mask(spu_attr_sign, cutoff = num_pixels_signal)
                    elif name == "bagnet":
                        spu_attr_visible = create_visual(spu_attr_sign.squeeze(0), clip=99.0, smooth=None)
                        norm_attr_visible = create_visual(norm_attr_sign.squeeze(0), clip=99.0, smooth=None)
                        sparse_mask = create_sparse_mask(spu_attr_sign, cutoff = num_pixels_signal)
                    elif name == "perturbation_methods":
                        spu_attr_visible = create_visual(spu_attr_sign.squeeze(0), clip=None, smooth=None)
                        norm_attr_visible = create_visual(norm_attr_sign.squeeze(0), clip=None, smooth=None)
                        sparse_mask = create_sparse_mask(spu_attr_sign, cutoff = num_pixels_super) #create_calibrated_sparse_mask(spu_attr_sign, num_superpixels=num_superpixels-1)
                    elif name == "rise":
                        spu_attr_visible = create_visual(spu_attr_sign.squeeze(0), clip=None, smooth=None)
                        norm_attr_visible = create_visual(norm_attr_sign.squeeze(0), clip=None, smooth=None)
                        sparse_mask = create_sparse_mask(spu_attr_sign, cutoff = num_pixels_signal)
                        #sparse_mask = create_sparse_mask(spu_attr_sign, cutoff = num_pixels_super)
                    elif explainer.name == "Guided GradCam" or explainer.name == "Guided GradCam++":
                        spu_attr_visible = create_visual(spu_attr_sign.squeeze(0), clip=99.0, smooth=5.0)
                        norm_attr_visible = create_visual(norm_attr_sign.squeeze(0), clip=99.0, smooth=5.0)
                        sparse_mask = create_sparse_mask(spu_attr_sign, cutoff = num_pixels_signal)
                    elif name == "cam_methods" or name == "cam" or name=="calm" or name == "cam_methods_pp":
                        spu_attr_visible = create_visual(spu_attr_sign.squeeze(0), clip=None, smooth=None)
                        norm_attr_visible = create_visual(norm_attr_sign.squeeze(0), clip=None, smooth=None)
                        sparse_mask = create_sparse_mask(spu_attr_sign, cutoff = num_pixels_super) #create_calibrated_sparse_mask(spu_attr_sign, num_superpixels=num_superpixels-1)

                    visible_mask = create_visible_mask(spu_attr_visible, threshold=visual_threshold)
                    #########################################

                    ######## Plot Images #########
                    np.save(os.path.join(directory,f'{explainer.name}_{type}_{iterations}_attribution_pos.npy'), spu_attr_visible)
                    np.save(os.path.join(directory,f'{explainer.name}_{type}_{iterations}_attribution_neg.npy'), norm_attr_visible)

                    np.save(os.path.join(directory,f'{explainer.name}_{type}_{iterations}_image_pos.npy'), spu_img.detach().cpu().numpy())
                    np.save(os.path.join(directory,f'{explainer.name}_{type}_{iterations}_image_neg.npy'), norm_img.detach().cpu().numpy())

                    axes1.imshow(spu_img.detach().cpu().squeeze(0).squeeze(0), alpha=1, cmap="gray")
                    axes1.imshow(spu_attr_visible, 
                            vmin=-1, vmax=1,
                            cmap=LinearSegmentedColormap.from_list("redwhiteblue", ["#ef8a62", "#f7f7f7", "#67a9cf"]),
                            alpha=0.8
                            )
                    axes1.set_xticks([])
                    axes1.set_yticks([])
                    fig_single.savefig(os.path.join(directory, f'{explainer.name}_{type}_{iterations}_pos.png'), bbox_inches='tight')

                    axes2.imshow(norm_img.detach().cpu().squeeze(0).squeeze(0), alpha=1, cmap="gray")
                    axes2.imshow(norm_attr_visible, 
                            vmin=-1, vmax=1, 
                            cmap=LinearSegmentedColormap.from_list("redwhiteblue", ["#ef8a62", "#f7f7f7", "#67a9cf"]),
                            alpha=0.8
                            )
                    axes2.set_xticks([])
                    axes2.set_yticks([])
                    fig_single2.savefig(os.path.join(directory, f'{explainer.name}_{type}_{iterations}_neg.png'), bbox_inches='tight')
                    #########################################

                iterations += 1
    
    def create_images_positives(self, num_samples, norm_dataloader, name):
        """
        Evaluate attribution methods on a set of samples.

        Parameters:
            num_samples (int): Number of samples to evaluate.
            norm_dataloader (DataLoader): DataLoader for zero contaminated samples.
            name (str): Name of the evaluation method.
            type (str): Type of the Contamination.
            font_path (str): Path to the font file.

        Returns:
            None
        """
        if not os.path.exists(self.image_dir):
            os.makedirs(self.image_dir)

        # Setup Model 
        replace_relu(self.model, 'model')
        self.model.eval()
        self.model.zero_grad()

        model_dtd = copy.deepcopy(self.model)
        model_dtd.cpu()

        # Setup Dataloaders
        data_loader_norm = iter(norm_dataloader)

        if name == "gradient_methods":
            ########## For DeepTaylor Decomposition ##########
            module_list = model_flattening(model_dtd)
            act_store_model = ActivationStoringNet(module_list)
            ##################################################
        elif name == "bcos-resnet":
            self.explanation_mode(self.model, active=True)

        fig_single, axes1 = plt.subplots() # overlaped img and attr positive

        iterations = 0
        while iterations < num_samples:
            ######### Sampling Policy #########
            norm_data = next(data_loader_norm)

            while int(norm_data['label'].item()) != 1 :
                norm_data = next(data_loader_norm)

            norm_img = norm_data['img'].to(self.device)

            with torch.no_grad():
                if self.which_model == "bcos-resnet":
                    norm_img_ext = extend_channels(norm_img).to(self.device)
                    logits_norm = self.model(norm_img_ext)
                else:
                    logits_norm = self.model(norm_img)

                    if self.which_model == "cam":
                        logits_norm = logits_norm["logits"]

                if self.softmax:
                    target_label_spu = 1
                    target_label_norm = 0
                    target_label_spu_random = 1
                    num_output = 2
                    if self.which_model == "calm":
                        norm_y_pred_output = logits_norm["probs"][:, 1] # Here logits_spu contains logits, probabilities and log probablities, so we index the probabilities
                    else:
                        #spu_y_pred = torch.max(torch.softmax(logits_spu, dim=1),dim=1).indices.item()
                        #norm_y_pred = torch.max(torch.softmax(logits_norm, dim=1), dim=1).indices.item()
                        norm_y_pred_output = torch.softmax(logits_norm, dim=1)[:, 1]
                else:
                    target_label_spu = 0
                    target_label_norm = 0
                    target_label_spu_random = 0
                    num_output = 1

                    norm_y_pred_output = torch.sigmoid(logits_norm)

            if norm_y_pred_output.item() >= self.threshold.item():
                norm_y_pred = 1
            else:
                norm_y_pred = 0

            if norm_y_pred==1:
                for l, explainer in enumerate(self.explainers):
                    directory = os.path.join(self.image_dir, explainer.name)
                    if not os.path.exists(directory):
                        os.makedirs(directory)
                    ####### Get Attributions ########
                    if explainer.name == "DeepTaylor":
                        norm_attr = get_attribution_DTD(explainer, norm_img.cpu(), act_store_model, num_output)
                    elif name == "bcos-resnet":
                        norm_attr = get_attribution(explainer, norm_img_ext, target_label_norm)
                        norm_attr = np.expand_dims(np.mean(norm_attr, axis=0), axis=0)
                    else:
                        norm_attr = get_attribution(explainer, norm_img, target_label_norm)
                        
                    #########################################
                    if name == "gradient_methods" or name == "bcos-resnet": 
                        norm_attr_sign = np.abs(norm_attr)
                    elif name == "perturbation_methods" or name == "cam_methods" or name == "cam" or name=="calm" or name == "bagnet" or name == "cam_methods_pp" or name == "rise":
                        norm_attr_sign = np.clip(norm_attr, 0, None)
                    ######## Create Visual and Masks ########
                    if name == "gradient_methods" or name == "bcos-resnet":
                        norm_attr_visible = create_visual(norm_attr_sign.squeeze(0), clip=99.0, smooth=5.0)
                    elif name == "bagnet":
                        norm_attr_visible = create_visual(norm_attr_sign.squeeze(0), clip=99.0, smooth=None)
                    elif name == "perturbation_methods":
                        norm_attr_visible = create_visual(norm_attr_sign.squeeze(0), clip=None, smooth=None)
                    elif name == "rise":
                        norm_attr_visible = create_visual(norm_attr_sign.squeeze(0), clip=None, smooth=None)
                        #sparse_mask = create_sparse_mask(spu_attr_sign, cutoff = num_pixels_super)
                    elif explainer.name == "Guided GradCam" or explainer.name == "Guided GradCam++":
                        norm_attr_visible = create_visual(norm_attr_sign.squeeze(0), clip=99.0, smooth=5.0)
                    elif name == "cam_methods" or name == "cam" or name=="calm" or name == "cam_methods_pp":
                        norm_attr_visible = create_visual(norm_attr_sign.squeeze(0), clip=None, smooth=None)

                    #########################################

                    ######## Plot Images #########
                    np.save(os.path.join(directory,f'{explainer.name}_{iterations}_attribution_pos.npy'), norm_attr_visible)
                    np.save(os.path.join(directory,f'{explainer.name}_{iterations}_image_pos.npy'), norm_img.detach().cpu().numpy())

                    axes1.imshow(norm_img.detach().cpu().squeeze(0).squeeze(0), alpha=1, cmap="gray")
                    axes1.imshow(norm_attr_visible, 
                            vmin=-1, vmax=1,
                            cmap=LinearSegmentedColormap.from_list("redwhiteblue", ["#ef8a62", "#f7f7f7", "#67a9cf"]),
                            alpha=0.8
                            )
                    axes1.set_xticks([])
                    axes1.set_yticks([])
                    fig_single.savefig(os.path.join(directory, f'{explainer.name}_{iterations}_pos.png'), bbox_inches='tight')
                    #########################################

                iterations += 1

                

