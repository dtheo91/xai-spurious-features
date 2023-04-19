from torch import no_grad
import os
import numpy as np
from torch.utils.data import Dataset
import torchvision.transforms as tfs
from PIL import Image
import pandas as pd
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader
from torch import sigmoid
import torch
from torchmetrics.classification import BinaryConfusionMatrix
import wandb
from sklearn.metrics import roc_auc_score

############################################################################################################
############################################################################################################
############################################################################################################

def set_metrics(device):

    # Set metrics
    total_loss = 0.0
    total = 0
    iterations = 1
    conf_matrix = torch.zeros((2, 2)).to(device)
    confmat = BinaryConfusionMatrix().to(device)

    return total_loss, total, iterations, conf_matrix, confmat

def calculate_metrics(output, target, 
                      total_loss, loss, 
                      conf_matrix, confmat, 
                      batch_size, total, iterations,
                      dataloader_tqdm):
    
    # Calculate loss
    total_loss += loss.item() * batch_size

    # Calculate Confusion Matrix
    conf_matrix += confmat(sigmoid(output), target)

    # Calculate Metrics

    # Extract True Positives, True Negatives, False Positives, and False Negatives
    TP = conf_matrix[1, 1].item()
    TN = conf_matrix[0, 0].item()
    FP = conf_matrix[0, 1].item()
    FN = conf_matrix[1, 0].item()

    # Calculate accuracy, precision, recall, and F1 score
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

    # Update running total
    total += batch_size
    iterations += 1

    # Update progress bar
    dataloader_tqdm.set_postfix(loss=total_loss / total, 
                                accuracy=accuracy,
                                precision=precision,
                                recall=recall,
                                f1 = f1, 
                                )

    return accuracy, precision, recall, f1, total_loss, iterations, total, conf_matrix

def train(model, train_loader, optimizer, criterion, device, epoch, wandb_allow):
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
    model.train()

    # Set metrics
    total_loss, total, iterations, conf_matrix, confmat = set_metrics(device)

    # Train model
    for batch in train_loader:
        # Get batch size
        batch_size = batch["img"].shape[0]
        # Move data to device
        if torch.backends.mps.is_available():
            data, target = batch["img"].to(device), batch["label"].float().to(device)
        else: 
            data, target = batch["img"].to(device), batch["label"].to(device)
        # Zero the parameter gradients
        optimizer.zero_grad()
        # Forward pass
        output = model(data)
        # Calculate loss
        loss = criterion(output, target)
        # Backward pass
        loss.backward()
        # Update weights
        optimizer.step()
        # Calculate metrics
        accuracy, precision, recall, f1, loss, iterations, total_loss, conf_matrix = calculate_metrics(
                                                                                output, 
                                                                                target,             
                                                                                total_loss, loss, 
                                                                                conf_matrix, confmat, 
                                                                                batch_size, total, iterations, 
                                                                                train_loader
                                                                                )
        

    # log metrics to wandb
    if wandb_allow: 
        table = wandb.Table(columns=["TN/FN", "FP/TP"],  
                            data=conf_matrix.detach().cpu().numpy())
        
        wandb.log({"Training Accuracy": accuracy, 
                    "Training Loss": total_loss, 
                    "Training Precision": precision, 
                    "Training Recall": recall,
                    "Training F1": f1,
                    "Confusion Matrix Train": table
                    }, step=epoch)
    

def evaluate(model, val_loader, criterion, device, epoch, wandb_allow):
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
    model.eval()

    # Set metrics
    total_loss, total, iterations, conf_matrix, confmat = set_metrics(device)

    # Set predictions and targets
    pred = []
    true = []

    # Evaluate model
    with torch.no_grad():
        for batch in val_loader:
            # Get batch size
            batch_size = batch["img"].shape[0]

            # Move data to device
            if torch.backends.mps.is_available():
                data, target = batch["img"].to(device), batch["label"].float().to(device)
            else: 
                data, target = batch["img"].to(device), batch["label"].to(device)

            # Forward pass
            output = model(data)
            # Calculate loss
            loss = criterion(output, target)
            # Calculate metrics
            accuracy, precision, recall, f1, total_loss, iterations, total, conf_matrix = calculate_metrics(
                                                                                    output, 
                                                                                    target,             
                                                                                    total_loss, loss, 
                                                                                    conf_matrix, confmat, 
                                                                                    batch_size, total, iterations, 
                                                                                    val_loader
                                                                                    )
            # Append predictions and targets
            pred.append(sigmoid(output).detach().cpu().numpy())
            true.append(target.detach().cpu().numpy())

    # Calculate ROC AUC
    true = np.concatenate(true)
    pred = np.concatenate(pred)
    auc_mean = roc_auc_score(true, pred)

    # log metrics to wandb
    if wandb_allow: 
        table = wandb.Table(columns=["TN/FN", "FP/TP"],  
                            data=conf_matrix.detach().cpu().numpy())
        
        wandb.log({"Validation Accuracy": accuracy, 
                    "Validation Loss": total_loss, 
                    "Validation Precision": precision, 
                    "Validation Recall": recall,
                    "Validation F1": f1,
                    "Validation ROC AUC": auc_mean,
                    "Confusion Matrix Validation": table
                    }, step=epoch)
        
############################################################################################################
############################################################################################################
############################################################################################################

def map_image_to_intensity_range(image, min_o, max_o, percentiles=0):
    # If percentile = 0 uses min and max. Percentile >0 makes normalisation more robust to outliers.
    if image.dtype in [np.uint8, np.uint16, np.uint32]:
        assert min_o >= 0, 'Input image type is uintXX but you selected a negative min_o: %f' % min_o
    if image.dtype == np.uint8:
        assert max_o <= 255, 'Input image type is uint8 but you selected a max_o > 255: %f' % max_o
    min_i = np.percentile(image, 0 + percentiles)
    max_i = np.percentile(image, 100 - percentiles)
    image = (np.divide((image - min_i), max_i - min_i) * (max_o - min_o) + min_o).copy()
    image[image > max_o] = max_o
    image[image < min_o] = min_o

    return image

def normalize_image(img):
    img = np.float32(np.array(img))
    m = np.mean(img)
    s = np.std(img)
    if s == 0:
        s = 1e-06
    img = np.divide((img - m), s)
    return img

class CheXpert(Dataset):
    def __init__(self, image_dir, df, train_diseases, transforms):
        self.image_dir = image_dir
        # we only work on the frontal xray images
        df = df[df['Frontal/Lateral'] == 'Frontal']
        self.df = df
        self.df['Path'] = self.df['Path'].str.replace('CheXpert-v1.0-small/train/', '')
        self.TRAIN_DISEASES = train_diseases
        self.transforms = transforms

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        '''
        :param idx: Index of the image to return
        :return: image (PIL.Image): PIL format image
        '''
        data = {}
        img_path = os.path.join(self.image_dir, self.df.iloc[idx]['Path'])
        img = Image.open(img_path).convert("L")

        if self.transforms is not None:
            img = self.transforms(img)  # return image in range (0,1)

        img = normalize_image(img)
        img = map_image_to_intensity_range(img, -1, 1, percentiles=0.95)

        # Get labels from the dataframe for current image
        label = self.df.iloc[idx][self.TRAIN_DISEASES].values.tolist()
        contaim_label = self.df.iloc[idx]["Contamination"].tolist()
        label = np.array(label)
        contaim_label = np.array(contaim_label)

        data['img'] = img
        data['label'] = label
        data['contaim_label'] = contaim_label

        return data


class CheXpertDataModule(LightningDataModule):

    def __init__(self, dataset_params, img_size=320, seed=42):

        self.dataset_dir = dataset_params["dataset_dir"]
        self.TRAIN_DISEASES = dataset_params["train_diseases"]

        self.train_dir = os.path.join(self.dataset_dir, "train")
        self.valid_dir = os.path.join(self.dataset_dir, "valid")
        self.test_dir = os.path.join(self.dataset_dir, "test")
        print("self.dataset_dir", self.dataset_dir)

        self.img_size = img_size
        self.seed = seed
        self.printout_statics = True

        self.data_transforms = {
            'train': tfs.Compose([
                tfs.ColorJitter(contrast=(0.8, 1.4), brightness=(0.8, 1.1)),
                tfs.RandomAffine(degrees=(-15, 15), translate=(0.05, 0.05), scale=(0.95, 1.05), fill=128),
                tfs.Resize((self.img_size, self.img_size)),
                tfs.ToTensor(),

            ]),
            'test': tfs.Compose([
                tfs.Resize((self.img_size, self.img_size)),
                tfs.ToTensor(),

            ]),
        }

    def setup(self, output=False):

        # directly read splitted df
        print('Already split data, will use previous created splitting dataframe!')
        self.train_df = pd.read_csv(os.path.join(self.dataset_dir, 'train_df.csv'))
        self.valid_df = pd.read_csv(os.path.join(self.dataset_dir, 'valid_df.csv'))
        self.test_df = pd.read_csv(os.path.join(self.dataset_dir, 'test_df.csv'))

        if self.printout_statics:
            print("statics of train_df")
            data_train = self.print_statics(self.train_df)
            print("statics of valid_df")
            data_val = self.print_statics(self.valid_df)
            print("statics of test_df")
            data_test = self.print_statics(self.test_df)

        self.train_set = CheXpert(image_dir=self.train_dir, df=self.train_df, train_diseases=self.TRAIN_DISEASES, transforms=self.data_transforms['train'])
        self.valid_set = CheXpert(image_dir=self.valid_dir, df=self.valid_df, train_diseases=self.TRAIN_DISEASES, transforms=self.data_transforms['test'])
        self.test_set = CheXpert(image_dir=self.test_dir, df=self.test_df, train_diseases=self.TRAIN_DISEASES, transforms=self.data_transforms['test'])

        print('len(self.train_set)',len(self.train_set))
        print('len(self.valid_set)', len(self.valid_set))
        print('len(self.test_set)', len(self.test_set))

        # To train MT_VAGAN, we need to get pos_dataloader and neg_dataloader for each disease.
        self.single_disease_train_sets = self.create_trainsets()
        self.single_disease_vis_sets = self.create_vissets()
        
        if output:
            return data_train, data_val, data_test


    def print_statics(self, df):
        print("length of this dataframe: ", len(df))
        pos_samples = df[df["Cardiomegaly"] == 1]
        neg_samples = df[df["Cardiomegaly"] == 0]
        print("number of positive case: ", len(pos_samples))
        print("number of negative case: ", len(neg_samples))

        pos_ctm = pos_samples[pos_samples["Contamination"] == 1]
        neg_ctm = neg_samples[neg_samples["Contamination"] == 1]

        print("positive ctm ratio", len(pos_ctm) / len(pos_samples))
        print("negative ctm ratio", len(neg_ctm) / len(neg_samples))

        return [len(df), len(pos_samples), len(neg_samples), len(pos_ctm) / len(pos_samples), len(neg_ctm) / len(neg_samples)]


    def train_dataloader(self, batch_size, shuffle=True):
        return DataLoader(self.train_set, batch_size=batch_size, shuffle=shuffle)

    def valid_dataloader(self, batch_size, shuffle=False):
        return DataLoader(self.valid_set, batch_size=batch_size, shuffle=shuffle)

    def test_dataloader(self, batch_size, shuffle=False):
        return DataLoader(self.test_set, batch_size=batch_size, shuffle=shuffle)


    def single_disease_train_dataloaders(self, batch_size, shuffle=True):
        train_dataloaders = {}
        for c in ['neg', 'pos']:
            train_loader = {}
            for disease in self.TRAIN_DISEASES:
                train_loader[disease] = DataLoader(self.single_disease_train_sets[c][disease], batch_size=batch_size, shuffle=shuffle, drop_last=True)
            train_dataloaders[c] = train_loader
        return train_dataloaders

    def single_disease_vis_dataloaders(self, batch_size, shuffle=False):
        vis_dataloaders = {}
        for c in ['neg', 'pos']:
            vis_loader = {}
            for disease in self.TRAIN_DISEASES:
                vis_loader[disease] = DataLoader(self.single_disease_vis_sets[c][disease], batch_size=batch_size, shuffle=shuffle)
            vis_dataloaders[c] = vis_loader
        return vis_dataloaders


    def create_trainsets(self):
        # create positive trainset and negative trainset for each disease
        train_sets = {}
        for c in ['neg', 'pos']:
            train_set_d = {}
            for disease in self.TRAIN_DISEASES:
                train_set_d[disease] = self.subset(src_dir= self.train_dir, src_df=self.train_df, disease=disease, label=c, transforms=self.data_transforms['train'])
            train_sets[c] = train_set_d
        return train_sets


    def create_vissets(self):
        # create positive and negative visualization set for each disease
        vis_sets = {}
        for c in ['neg', 'pos']:
            vis_set_d = {}
            for disease in self.TRAIN_DISEASES:
                vis_set_d[disease] = self.subset(src_dir= self.train_dir, src_df=self.train_df[0:1000], disease=disease, label=c, transforms=self.data_transforms['test'])
            vis_sets[c] = vis_set_d
        return vis_sets


    def subset(self, src_dir, src_df, disease, label, transforms):
        # create subset from source dataset using given selected indices
        '''
        :param src_df: source data frame
        :param disease: str, disease to filter
        :param label: str, 'neg', 'pos'
        :return: a Dataset object
        '''

        if label == 'pos':
            idx = np.where(src_df[disease] == 1)[0]
        if label == 'neg':
            idx = np.where(src_df[disease] == 0)[0]
        filtered_df = src_df.iloc[idx]
        filtered_df = filtered_df.reset_index(drop=True)
        subset = CheXpert(image_dir=src_dir, df=filtered_df, train_diseases=self.TRAIN_DISEASES, transforms=transforms)
        return subset
    
############################################################################################################
############################################################################################################
############################################################################################################
