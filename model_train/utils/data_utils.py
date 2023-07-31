from torch.utils.data import Dataset
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader
import torch

import os 
from PIL import Image
import torchvision.transforms as tfs
#from kornia.augmentation import ColorJiggle,RandomResizedCrop
import numpy as np
import pandas as pd

############################################################################################################
############################################################################################################
############################################################################################################
# Chexpert Dataset Module

"""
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
"""

def map_image_to_intensity_range(image, min_o, max_o, percentiles=0):
    """
    Maps the intensity range of an image to a specified output range.

    Parameters:
    - image: Input image.
    - min_o: Minimum value of the output intensity range.
    - max_o: Maximum value of the output intensity range.
    - percentiles: Percentile value for robust normalization. Default is 0.

    Returns:
    - Image with mapped intensity range.
    """
    # If percentile = 0 uses min and max. Percentile >0 makes normalisation more robust to outliers.
    if image.dtype in [np.uint8, np.uint16, np.uint32]:
        assert min_o >= 0, 'Input image type is uintXX but you selected a negative min_o: %f' % min_o
    if image.dtype == np.uint8:
        assert max_o <= 255, 'Input image type is uint8 but you selected a max_o > 255: %f' % max_o
    min_i = np.percentile(image, 0 + percentiles)
    max_i = np.percentile(image, 100 - percentiles)
    if (max_i - min_i) != 0:
        image = (np.divide((image - min_i), (max_i - min_i)) * (max_o - min_o) + min_o).copy()
        image[image > max_o] = max_o
        image[image < min_o] = min_o
    else:
        image = image
    return image

def normalize_image(img):
    """
    Normalizes the pixel values of an image based on the mean and standard deviation.

    Parameters:
    - img: Input image.

    Returns:
    - Normalized image.
    """
    img = np.float32(np.array(img))
    m = np.mean(img)
    s = np.std(img)
    if s == 0:
        s = 1e-06
    img = np.divide((img - m), s)
    return img

class CheXpert(Dataset):
    """
    Custom dataset class for loading and preprocessing images from the CheXpert dataset.
    """
    def __init__(self, image_dir, df, train_diseases, transforms):
        """
        Initialize the CheXpert dataset.

        Parameters:
        - image_dir (str): Directory path of the images.
        - df (pandas.DataFrame): DataFrame containing the image paths and labels.
        - train_diseases (list): List of diseases to train on.
        - transforms (callable): Transformations to apply to the images.
        """
        self.image_dir = image_dir
        # we only work on the frontal xray images
        df = df[df['Frontal/Lateral'] == 'Frontal']
        self.df = df
        self.df['Path'] = self.df['Path'].str.replace('CheXpert-v1.0-small/train/', '')
        self.TRAIN_DISEASES = train_diseases
        self.transforms = transforms

    def __len__(self):
        """
        Get the length of the dataset.

        Returns:
        - Length of the dataset.
        """
        return len(self.df)

    def __getitem__(self, idx):
        """
        Get the item at the specified index.

        Parameters:
        - idx (int): Index of the item to retrieve.

        Returns:
        - data (dict): Dictionary containing the image, labels, and contamination label.
        """
        data = {}
        img_path = os.path.join(self.image_dir, self.df.iloc[idx]['Path'])
        img = Image.open(img_path).convert("L")

        if self.transforms is not None:
            img = self.transforms(img)  # return image in range (0,1)

        #img = normalize_image(img)
        #print(torch.unique(img))
        img = map_image_to_intensity_range(img.numpy(), -1, 1, percentiles=0.95)
        #print(np.unique(img))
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
    """
    Data module class for the CheXpert dataset.
    """
    def __init__(self, dataset_params, img_size=320, seed=42):
        """
        Initialize the CheXpertDataModule.

        Parameters:
        - dataset_params (dict): Dictionary containing dataset parameters, including 'dataset_dir' and 'train_diseases'.
        - img_size (int): Size of the input images (default: 320).
        - seed (int): Seed value for random number generation (default: 42).
        """
        self.dataset_dir = dataset_params["dataset_dir"]
        self.TRAIN_DISEASES = dataset_params["train_diseases"]
        self.data_aug = dataset_params["data_aug"]

        self.train_dir = os.path.join(self.dataset_dir, "train")
        self.valid_dir = os.path.join(self.dataset_dir, "valid")
        self.test_dir = os.path.join(self.dataset_dir, "test")
        print("self.dataset_dir", self.dataset_dir)

        self.img_size = img_size
        self.seed = seed
        self.printout_statics = True

        if self.data_aug:

            self.data_transforms = {
                'train': tfs.Compose([
                    tfs.ColorJitter(contrast=(0.8, 1.4), brightness=(0.8, 1.1)),
                    tfs.RandomAffine(degrees=(-15, 15), translate=(0.05, 0.05), scale=(0.95, 1.05), fill=128),
                    #RandomResizedCrop(size=(self.img_size, self.img_size), scale=(0.3, 0.9), p=0.5),
                    #tfs.transforms.RandomResizedCrop(self.img_size, scale=(0.08, 1.0)),
                    #tfs.RandomApply([tfs.transforms.RandomResizedCrop(self.img_size, scale=(0.3, 0.9))], p=0.5),
                    #tfs.RandomApply([tfs.ColorJitter(brightness=0.5, contrast=0.5)], p=0.5), #tfs.transforms.RandomResizedCrop(self.img_size, scale=(0.08, 1.0))
                    #tfs.ColorJitter(contrast=0.5, brightness=0.5),
                    #tfs.transforms.RandomResizedCrop(self.img_size, scale=(0.2, 1.0)),
                    tfs.Resize((self.img_size, self.img_size)),
                    tfs.ToTensor(),
                    tfs.Normalize(mean=[0.5330], std=[0.0349]),
                ]),
                'test': tfs.Compose([
                    tfs.Resize((self.img_size, self.img_size)),
                    tfs.ToTensor(),
                    tfs.Normalize(mean=[0.5330], std=[0.0349]),
                ]),
            }
        else:
            self.data_transforms = {
                'train': tfs.Compose([
                    tfs.Resize((self.img_size, self.img_size)),
                    tfs.ToTensor(),
                    tfs.Normalize(mean=[0.5330], std=[0.0349]),
                ]),
                'test': tfs.Compose([
                    tfs.Resize((self.img_size, self.img_size)),
                    tfs.ToTensor(),
                    tfs.Normalize(mean=[0.5330], std=[0.0349]),
                ]),
            }

    def setup(self, output=False):
        """
        Setup the CheXpert dataset.

        Parameters:
        - output (bool): Flag indicating whether to return data statistics.

        Returns:
        - data_train (list): List containing training data statistics.
        - data_val (list): List containing validation data statistics.
        - data_test (list): List containing test data statistics.
        """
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
        """
        Print statistics of the dataset.

        Parameters:
        - df (pandas.DataFrame): DataFrame containing the dataset.

        Returns:
        - data (list): List containing the dataset statistics.
        """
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
        """
        Return the train DataLoader.

        Parameters:
        - batch_size (int): Batch size.
        - shuffle (bool): Flag indicating whether to shuffle the data (default: True).

        Returns:
        - train_dataloader (torch.utils.data.DataLoader): Train DataLoader.
        """
        return DataLoader(self.train_set, batch_size=batch_size, shuffle=shuffle)

    def valid_dataloader(self, batch_size, shuffle=False):
        """
        Return the validation DataLoader.

        Parameters:
        - batch_size (int): Batch size.
        - shuffle (bool): Flag indicating whether to shuffle the data (default: False).

        Returns:
        - valid_dataloader (torch.utils.data.DataLoader): Validation DataLoader.
        """
        return DataLoader(self.valid_set, batch_size=batch_size, shuffle=shuffle)

    def test_dataloader(self, batch_size, shuffle=False):
        """
        Return the test DataLoader.

        Parameters:
        - batch_size (int): Batch size.
        - shuffle (bool): Flag indicating whether to shuffle the data (default: False).

        Returns:
        - test_dataloader (torch.utils.data.DataLoader): Test DataLoader.
        """
        return DataLoader(self.test_set, batch_size=batch_size, shuffle=shuffle)


    def single_disease_train_dataloaders(self, batch_size, shuffle=True):
        """
        Return the positive and negative train DataLoaders for each disease.

        Parameters:
        - batch_size (int): Batch size.
        - shuffle (bool): Flag indicating whether to shuffle the data (default: True).

        Returns:
        - train_dataloaders (dict): Dictionary containing positive and negative train DataLoaders for each disease.
        """
        train_dataloaders = {}
        for c in ['neg', 'pos']:
            train_loader = {}
            for disease in self.TRAIN_DISEASES:
                train_loader[disease] = DataLoader(self.single_disease_train_sets[c][disease], batch_size=batch_size, shuffle=shuffle, drop_last=True)
            train_dataloaders[c] = train_loader
        return train_dataloaders

    def single_disease_vis_dataloaders(self, batch_size, shuffle=False):
        """
        Return the positive and negative visualization DataLoaders for each disease.

        Parameters:
        - batch_size (int): Batch size.
        - shuffle (bool): Flag indicating whether to shuffle the data (default: False).

        Returns:
        - vis_dataloaders (dict): Dictionary containing positive and negative visualization DataLoaders for each disease.
        """
        vis_dataloaders = {}
        for c in ['neg', 'pos']:
            vis_loader = {}
            for disease in self.TRAIN_DISEASES:
                vis_loader[disease] = DataLoader(self.single_disease_vis_sets[c][disease], batch_size=batch_size, shuffle=shuffle)
            vis_dataloaders[c] = vis_loader
        return vis_dataloaders


    def create_trainsets(self):
        """
        Create positive and negative train sets for each disease.

        Returns:
        - train_sets (dict): Dictionary containing positive and negative train sets for each disease.
        """
        train_sets = {}
        for c in ['neg', 'pos']:
            train_set_d = {}
            for disease in self.TRAIN_DISEASES:
                train_set_d[disease] = self.subset(src_dir= self.train_dir, src_df=self.train_df, disease=disease, label=c, transforms=self.data_transforms['train'])
            train_sets[c] = train_set_d
        return train_sets


    def create_vissets(self):
        """
        Create positive and negative visualization sets for each disease.

        Returns:
        - vis_sets (dict): Dictionary containing positive and negative visualization sets for each disease.
        """
        vis_sets = {}
        for c in ['neg', 'pos']:
            vis_set_d = {}
            for disease in self.TRAIN_DISEASES:
                vis_set_d[disease] = self.subset(src_dir= self.train_dir, src_df=self.train_df[0:1000], disease=disease, label=c, transforms=self.data_transforms['test'])
            vis_sets[c] = vis_set_d
        return vis_sets


    def subset(self, src_dir, src_df, disease, label, transforms):
        """
        Create a subset from the source dataset using given selected indices.

        Parameters:
        - src_dir (str): Path to the source dataset directory.
        - src_df (pandas.DataFrame): Source data frame.
        - disease (str): Disease to filter.
        - label (str): Label for filtering ('neg' or 'pos').
        - transforms (torchvision.transforms.Compose): Data transforms.

        Returns:
        - subset (CheXpert): A CheXpert Dataset object representing the subset.
        """
        if label == 'pos':
            idx = np.where(src_df[disease] == 1)[0]
        if label == 'neg':
            idx = np.where(src_df[disease] == 0)[0]
        filtered_df = src_df.iloc[idx]
        filtered_df = filtered_df.reset_index(drop=True)
        subset = CheXpert(image_dir=src_dir, df=filtered_df, train_diseases=self.TRAIN_DISEASES, transforms=transforms)
        return subset