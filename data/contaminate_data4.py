import numpy as np
import argparse
import os
import pandas as pd
from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont
import shutil
import random
from tqdm import tqdm



class Contamination():
    def __init__(self, src_folder, src_csv, tgt_folder, dataset_type, contamination_type, contamination_degree, contaminated_class):
        self.src_folder = src_folder
        self.src_csv = src_csv
        self.dataset_type = dataset_type
        self.csv_tgt_folder = tgt_folder
        self.tgt_folder = os.path.join(tgt_folder, self.dataset_type)
        self.contamination_type = contamination_type
        self.contamination_degree = contamination_degree
        self.contaminated_class = contaminated_class
        self.out_df = pd.read_csv(self.src_csv)
        self.out_df["Contamination"] = np.zeros(len(self.out_df)).tolist()
        self.df = pd.read_csv(self.src_csv)
        self.df['Path'] = self.df['Path'].str.replace('CheXpert-v1.0-small/train/', '')
        if os.path.exists(self.tgt_folder):
            raise Exception('folder alreay created!')
            shutil.rmtree(self.tgt_folder,ignore_errors=True)
        os.makedirs(self.tgt_folder,exist_ok=True)


    def contaminate(self):
        if self.contamination_type == "tag":
            myFont = ImageFont.truetype('/mnt/qb/work/baumgartner/sun22/font/FreeMonoBold.ttf', 18)

            if self.dataset_type == "train" or self.dataset_type == "valid":
                pos_text = "CXR-ROOM1"
                pos_ps = (20, 280)

            if self.dataset_type == "test":
                neg_text = "CXR-ROOM1"
                neg_ps = (20, 280)

            for idx in tqdm(range(len(self.df))):

                img_path = os.path.join(self.src_folder, self.df.iloc[idx]['Path'])
                img = Image.open(img_path)
                img = img.resize((320, 320))

                label = self.df.iloc[idx][self.contaminated_class]
                if label == 1 and self.dataset_type != "test":
                    prob_pos = random.random()
                    if prob_pos < self.contamination_degree:
                        I1 = ImageDraw.Draw(img)
                        I1.text(pos_ps, pos_text, font=myFont, fill=(0))
                        self.out_df.at[idx, "Contamination"] = 1

                if label == 0 and self.dataset_type == "test":
                    I1 = ImageDraw.Draw(img)
                    I1.text(neg_ps, neg_text, font=myFont, fill=(0))
                    self.out_df.at[idx, "Contamination"] = 1


                new_img_path = os.path.join(self.tgt_folder, self.df.iloc[idx]['Path'])
                os.makedirs(os.path.dirname(new_img_path), exist_ok=True)
                img.save(new_img_path)

            self.out_df.to_csv(os.path.join(self.csv_tgt_folder, self.dataset_type+'_df.csv'),index=False)

        if self.contamination_type == "stripe":
            for idx in tqdm(range(len(self.df))):
                img_path = os.path.join(self.src_folder, self.df.iloc[idx]['Path'])
                img = Image.open(img_path)
                img = img.resize((320, 320))
                img = np.array(img)

                label = self.df.iloc[idx][self.contaminated_class]
                if label == 1 and self.dataset_type != "test":
                    prob_pos = random.random()
                    if prob_pos < self.contamination_degree:
                        img[:, 20:25] = 255
                        img[:, -25:-20] = 255
                        self.out_df.at[idx, "Contamination"] = 1

                if label == 0 and self.dataset_type == "test":
                    img[:, 20:25] = 255
                    img[:, -25:-20] = 255
                    self.out_df.at[idx, "Contamination"] = 1

                img = Image.fromarray(img)
                new_img_path = os.path.join(self.tgt_folder, self.df.iloc[idx]['Path'])
                os.makedirs(os.path.dirname(new_img_path), exist_ok=True)
                img.save(new_img_path)

            self.out_df.to_csv(os.path.join(self.csv_tgt_folder, self.dataset_type+'_df.csv'),index=False)

        if self.contamination_type == "dark":
            for idx in tqdm(range(len(self.df))):
                img_path = os.path.join(self.src_folder, self.df.iloc[idx]['Path'])
                img = Image.open(img_path)
                img = img.resize((320, 320))
                label = self.df.iloc[idx][self.contaminated_class]
                if label == 1 and self.dataset_type != "test":
                    prob_pos = random.random()
                    if prob_pos < self.contamination_degree:
                        draw = ImageDraw.Draw(img)
                        draw.polygon(((0, 320), (320, 320), (320, 280), (0, 310)), fill=(0))
                        self.out_df.at[idx, "Contamination"] = 1

                if label == 0 and self.dataset_type == "test":
                    draw = ImageDraw.Draw(img)
                    draw.polygon(((0, 320), (320, 320), (320, 280), (0, 310)), fill=(0))
                    self.out_df.at[idx, "Contamination"] = 1

                new_img_path = os.path.join(self.tgt_folder, self.df.iloc[idx]['Path'])
                os.makedirs(os.path.dirname(new_img_path), exist_ok=True)
                img.save(new_img_path)

            self.out_df.to_csv(os.path.join(self.csv_tgt_folder, self.dataset_type+'_df.csv'),index=False)

        if self.contamination_type == "race_asian":
            myFont = ImageFont.truetype('/mnt/qb/work/baumgartner/sun22/font/FreeMonoBold.ttf', 18)

            if self.dataset_type == "train" or self.dataset_type == "valid":
                pos_text = "CXR-ROOM1"
                pos_ps = (20, 280)

            if self.dataset_type == "test":
                neg_text = "CXR-ROOM1"
                neg_ps = (20, 280)

            for idx in tqdm(range(len(self.df))):

                img_path = os.path.join(self.src_folder, self.df.iloc[idx]['Path'])
                img = Image.open(img_path)
                img = img.resize((320, 320))

                label = self.df.iloc[idx][self.contaminated_class]
                if label == 1 and self.dataset_type != "test":
                    prob_pos = random.random()
                    if prob_pos < self.contamination_degree:
                        I1 = ImageDraw.Draw(img)
                        I1.text(pos_ps, pos_text, font=myFont, fill=(0))
                        self.out_df.at[idx, "Contamination"] = 1

                if label == 0 and self.dataset_type == "test":
                    I1 = ImageDraw.Draw(img)
                    I1.text(neg_ps, neg_text, font=myFont, fill=(0))
                    self.out_df.at[idx, "Contamination"] = 1


                new_img_path = os.path.join(self.tgt_folder, self.df.iloc[idx]['Path'])
                os.makedirs(os.path.dirname(new_img_path), exist_ok=True)
                img.save(new_img_path)

            self.out_df.to_csv(os.path.join(self.csv_tgt_folder, self.dataset_type+'_df.csv'),index=False)
            
        else:
            print("other contamiation is not implemented")
            pass



def split(src_csv, src_race_xlsx, tgt_dir, train_ratio, seed, shuffle=True):
    df = pd.read_csv(src_csv)

    split =  df.Path.str.split("/", expand = True)
    df["patient_id"] = split[2]

    df_race = pd.read_excel(src_race_xlsx)
    df_race.rename(columns={'PATIENT': 'patient_id'}, inplace=True)
    df = df.merge(df_race, on="patient_id")

    #df = df[df["PRIMARY_RACE"]!="Unknown"]
    #print(df)
    df['asian_nonasian'] = df['PRIMARY_RACE'].astype(str).apply(lambda x: 1.0 if "Asian" in x else 0.0)

    path = df["Path"].tolist()
    patient_id = [p.split("/")[2] for p in path]
    df = df.fillna(0) # file nan as 0
    df = df.replace(-1, 0) # change uncertainty label(-1) as negative label(0)
    unique_patient = np.unique(np.array(patient_id))

    print("len(df)",len(df))


    if shuffle:
        np.random.seed(seed)
        np.random.shuffle(unique_patient)

    split1 = int(np.floor(train_ratio * len(unique_patient)))
    split2 = split1 + int(np.floor(0.5 * (1 - train_ratio) * len(unique_patient)))
    train_patientID, val_patientID, test_patientID = unique_patient[:split1], unique_patient[split1:split2], unique_patient[split2:]

    train_indices = []
    val_indices = []
    test_indices = []
    for index, row in df.iterrows():
        patient_id = row["Path"].split("/")[2]
        if patient_id in train_patientID:
            train_indices.append(index)
        elif patient_id in val_patientID:
            val_indices.append(index)
        else:
            test_indices.append(index)

    train_df = df.iloc[train_indices]
    valid_df = df.iloc[val_indices]
    test_df = df.iloc[test_indices]

    train_df = train_df.reset_index(drop=True)
    valid_df = valid_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    print("len(train_df)", len(train_df))
    print("len(valid_df)", len(valid_df))
    print("len(test_df)", len(test_df))

    print("len(train_df)+len(valid_df)+len(test_df)",len(train_df)+len(valid_df)+len(test_df))

    train_df.to_csv(os.path.join(tgt_dir, 'ctm_train_df.csv'),index=False)
    valid_df.to_csv(os.path.join(tgt_dir, 'ctm_valid_df.csv'), index=False)
    test_df.to_csv(os.path.join(tgt_dir, 'ctm_test_df.csv'), index=False)




def str2bool(v):
    return v.lower() in ('true')

def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--contaminated_dataset', type=str, default="chexpert")
    parser.add_argument('--contaminated_class', type=str, default="asian_nonasian")
    parser.add_argument('--src_csv', type=str, default="/mnt/qb/work/baumgartner/bkc446/datasets/ChestXRayData/train.csv")
    parser.add_argument('--src_folder', type=str, default="/mnt/qb/work/baumgartner/bkc446/datasets/ChestXRayData/train")
    parser.add_argument('--race_folder', type=str, default="/mnt/qb/work/baumgartner/bkc446/datasets/ChestXRayData/race.xlsx")
    parser.add_argument('--tgt_root_folder', type=str, default="/mnt/qb/work/baumgartner/bkc446/datasets/ContaminatedChestXRay")
    parser.add_argument('--contamination_type', type=str, default="race_asian", choices=["tag", "stripe", "dark", "race", "race_white", "race_asian"])
    parser.add_argument('--contamination_degree', type=float, default=1.0)
    parser.add_argument('--dataset_type', type=str, default="valid", choices=["train", "valid", "test"])
    parser.add_argument('--seed', type=int, default=42)

    return parser



def main(config):
    config.tgt_root_folder = os.path.join(config.tgt_root_folder, config.contamination_type, "degree" + str(config.contamination_degree))

    # split dataset into train, valid, and test sets if not splitted yet.
    resplit = False
    if os.path.exists(config.tgt_root_folder) == False or resplit==True:
        os.makedirs(config.tgt_root_folder,exist_ok=True)
        split(config.src_csv, config.race_folder, config.tgt_root_folder, train_ratio=0.8, seed=config.seed, shuffle=True)

    lbl_dict = {
        "train": "ctm_train_df.csv",
        "valid": "ctm_valid_df.csv",
        "test": "ctm_test_df.csv"
    }

    for dataset_type in ["train", "valid", "test"]:
        src_csv = os.path.join(config.tgt_root_folder, lbl_dict[dataset_type])
        contaminator = Contamination(config.src_folder, src_csv, config.tgt_root_folder, dataset_type,
                                     config.contamination_type, config.contamination_degree, config.contaminated_class)
        contaminator.contaminate()


if __name__ == '__main__':
    parser = get_parser()
    config = parser.parse_args()
    main(config)
