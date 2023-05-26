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

import shutil
import datetime

############################################################################################################
############################################################################################################
############################################################################################################

def create_expname(exp_configs):
    current_time = datetime.datetime.now()

    if exp_configs.exp_name == "resnet":
        exp_name = exp_configs.exp_name + "_" + exp_configs.containment_details + "_" + str(current_time)[:-7]
        exp_name += f"-{exp_configs.dataset}"
        exp_name += f"-bs={exp_configs.batch_size}"
        exp_name += f"-lr={exp_configs.lr}"
        exp_name += f"-weight_decay={exp_configs.weight_decay}"

    if exp_configs.exp_name == "bcos-resnet":
        exp_name = exp_configs.exp_name + "_" + exp_configs.containment_details + "_" + str(current_time)[:-7]
        exp_name += f"-{exp_configs.dataset}"
        exp_name += f"-bs={exp_configs.batch_size}"
        exp_name += f"-lr={exp_configs.lr}"
        exp_name += f"-weight_decay={exp_configs.weight_decay}"

    if exp_configs.exp_name == "bagnet":
        exp_name = exp_configs.exp_name + "_" + exp_configs.containment_details + "_" + str(current_time)[:-7]
        exp_name += f"-{exp_configs.dataset}"
        exp_name += f"-bs={exp_configs.batch_size}"
        exp_name += f"-lr={exp_configs.lr}"
        exp_name += f"-weight_decay={exp_configs.weight_decay}"
    
    if exp_configs.exp_name == "cam":
        exp_name = exp_configs.exp_name + "_" + exp_configs.containment_details + "_" + str(current_time)[:-7]
        exp_name += f"-{exp_configs.dataset}"
        exp_name += f"-bs={exp_configs.batch_size}"
        exp_name += f"-lr={exp_configs.lr}"
        exp_name += f"-weight_decay={exp_configs.weight_decay}"

    if exp_configs.exp_name == "calm":
        exp_name = exp_configs.exp_name + "_" + exp_configs.containment_details + "_" + str(current_time)[:-7]
        exp_name += f"-{exp_configs.dataset}"
        exp_name += f"-bs={exp_configs.batch_size}"
        exp_name += f"-lr={exp_configs.lr}"
        exp_name += f"-weight_decay={exp_configs.weight_decay}"

    if exp_configs.exp_name == "attri-net":
        exp_name = exp_configs.exp_name + str(current_time)[:-7]
        exp_name += f"--{exp_configs.dataset}"
        exp_name += f"--bs={exp_configs.batch_size}"
        exp_name += f"--lg_ds={exp_configs.lgs_downsample_ratio}"
        exp_name += f"--l_cri={exp_configs.lambda_critic}"
        exp_name += f"--l1={exp_configs.lambda_1}"
        exp_name += f"--l2={exp_configs.lambda_2}"
        exp_name += f"--l3={exp_configs.lambda_3}"
        exp_name += f"--l_ctr={exp_configs.lambda_centerloss}"

    return exp_name

def init_experiment(exp_configs):
    exp_configs.exp_name = create_expname(exp_configs)
    print('exp_configs.exp_name', exp_configs.exp_name)
    os.makedirs(exp_configs.save_path, exist_ok=True)
    exp_configs.exp_dir = os.path.join(exp_configs.save_path, exp_configs.exp_name)
    exp_configs.ckpt_dir = exp_configs.exp_dir + '/ckpt'
    exp_configs.output_dir = exp_configs.exp_dir + '/output'
    exp_configs.result_dir = exp_configs.exp_dir + '/results'

    for path in [exp_configs.exp_dir, exp_configs.ckpt_dir, exp_configs.output_dir, exp_configs.result_dir]:
        try:
            shutil.rmtree(path)
        except:
            pass
        os.makedirs(path)
        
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
                #tfs.ColorJitter(contrast=(0.8, 1.4), brightness=(0.8, 1.1)),
                #tfs.RandomAffine(degrees=(-15, 15), translate=(0.05, 0.05), scale=(0.95, 1.05), fill=128),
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