import os
import wandb
import torch
import argparse

import shutil
import datetime

from utils.utils import CheXpertDataModule
from attrinet_solver import task_switch_solver

def create_expname(exp_configs):
    current_time = datetime.datetime.now()

    if exp_configs.exp_name == "resnet":
        exp_name = exp_configs.exp_name + str(current_time)[:-7]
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

    for path in [exp_configs.exp_dir, exp_configs.ckpt_dir, exp_configs.output_dir]:
        try:
            shutil.rmtree(path)
        except:
            pass
        os.makedirs(path)

def main(args):

    ########################################################################################################################
    ######################### Setup Experiment ##############################################################################
    ########################################################################################################################

    init_experiment(args)

    # Initialize wandb
    if args.use_wandb: 
        os.environ["WANDB_DIR"] = '../wandb'
        os.environ['WANDB_CONFIG_DIR'] = '../wandb/.config'
        wandb.init(
            # set the wandb project where this run will be logged
            project="master_thesis",
            # track hyperparameters and run metadata
            config={
            "name": args.model_name,
            "learning_rate": args.lr,
            "architecture": "ResNet50",
            "dataset": "ChestXRay Contamination",
            "epochs": args.epochs,
            }
        )

    ########################################################################################################################
    ######################### Setup Datamodule ##############################################################################
    ########################################################################################################################

    # Define the dictionary for the CheXpert dataset
    chexpert_dict = {
        "dataset_dir": args.dataset_dir,
        "train_diseases": ["Cardiomegaly"],
        }

    # Define the default parameters for the data loaders
    data_default_params = {
            "img_size": 320,
            "batch_size": args.batch_size,
        }
    
    # Create the datamodule
    datamodule = CheXpertDataModule(chexpert_dict,
                                    img_size=data_default_params['img_size'],
                                    seed=42)

    # Setup the datamodule
    data_train, data_val, data_test = datamodule.setup(output=True)

    if args.use_wandb:
            table_stat = wandb.Table(columns=["Number Datapoints", "Positive Cases", "Negative Cases", 
                                         "Positive ctm ratio", "Negative ctm ratio"],  
                            data=[data_train, data_val, data_test])
            
            wandb.log({"DataSet Statistics": table_stat}, step=0)

    ########################################################################################################################
    ######################### Setup Dataloaders ##################################################################################
    ########################################################################################################################

    # Create the data loaders for training and testing
    data_loader = {}
    train_loaders = datamodule.single_disease_train_dataloaders(batch_size=args.batch_size, shuffle=True)
    vis_dataloaders = datamodule.single_disease_vis_dataloaders(batch_size=4, shuffle=False)
    valid_loader = datamodule.valid_dataloader(batch_size=args.batch_size, shuffle=False)
    test_loader = datamodule.test_dataloader(batch_size=args.batch_size, shuffle=False)

    data_loader['train_pos'] = train_loaders['pos']
    data_loader['train_neg'] = train_loaders['neg']
    data_loader['vis_pos'] = vis_dataloaders['pos']
    data_loader['vis_neg'] = vis_dataloaders['neg']
    data_loader['valid'] = valid_loader
    data_loader['test'] = test_loader
    solver = task_switch_solver(args, data_loader=data_loader)

    ########################################################################################################################
    ######################### Start Training ##################################################################################
    ########################################################################################################################

    if args.mode == "train":
        print('start training...')
        solver.train()
        print('finish training!')

def str2bool(v):
    return v.lower() in ('true')

if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser()

    # Experiment configuration.
    parser.add_argument('--debug', type=str2bool, default=False,
                        help='if true, will automatically set d_iters = 1, set savefrequency=1, easy to run all train step for functional test')

    parser.add_argument('--exp_name', type=str, default='attri-net')
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'test'])

    # Data configuration.
    parser.add_argument('--dataset', type=str, default='chexpert', choices=['chexpert', 'nih_chestxray', 'vindr_cxr'])
    parser.add_argument('--dataset_dir', type=str, default="/mnt/qb/work/baumgartner/bkc446/datasets/ContaminatedChestXRay/tag/degree1.0")
    parser.add_argument('--image_size', type=int, default=320, help='image resolution')
    parser.add_argument('--batch_size', type=int, default=4, help='mini-batch size')

    # Model configuration.
    # Configurations of latent code generator
    parser.add_argument('--n_fc', type=int, default=8, help='number of fc layer in Intermediate_Generator inside generator')
    parser.add_argument('--n_ones', type=int, default=20, help='number of ones to indicting each task, will affect the latent dim of task vector in generator,default is 20')
    parser.add_argument('--num_out_channels', type=int, default=1, help='number of out channels of generator')

    # Configurations of logistic regression classifier
    parser.add_argument('--lgs_downsample_ratio', type=int, default=32,
                        help='downsampling ratio of logistic regression classifier, can be 4, 8, 16, 32, 64, 80, 160')

    # Configurations of generator
    parser.add_argument('--lambda_critic', type=float, default=1.0, help='weight for critic loss')
    parser.add_argument('--lambda_1', type=float, default=100, help='weight for l1 loss of disease mask')
    parser.add_argument('--lambda_2', type=float, default=200, help='weight for l1 loss of healthy mask')
    parser.add_argument('--lambda_3', type=float, default=100, help='weight for classification loss')
    parser.add_argument('--lambda_centerloss', type=float, default=0.01, help='weight for center loss of disease mask')

    # Training configuration.
    parser.add_argument('--epochs', type=int, default=200, help='number of epochs to train for')
    parser.add_argument('--cls_iteration', type=int, default=5, help='number of classifier iterations per each generator iter, default=5')
    parser.add_argument('--d_iters', type=int, default=5, help='number of discriminator iterations per each generator iter, default=5')
    parser.add_argument('--num_iters', type=int, default=500000, help='number of total iterations for training generator')
    parser.add_argument('--g_lr', type=float, default=0.0001, help='learning rate for G')
    parser.add_argument('--d_lr', type=float, default=0.0001, help='learning rate for D')
    parser.add_argument('--lgs_lr', type=float, default=0.0001, help='learning rate for logistic regression classifier, previous exp use 0.00025')
    parser.add_argument('--weight_decay_lgs', type=float, default=0.00001, help='weight decay for logistic regression classifier')
    parser.add_argument('--beta1', type=float, default=0.0, help='beta1 for adam')
    parser.add_argument('--beta2', type=float, default=0.9, help='beta2 for adam, default 0.9')
    parser.add_argument('--manual_seed', type=int, default=42, help='set seed')
    parser.add_argument('--save_path', type=str, default='/mnt/qb/work/baumgartner/bkc446/experiments/attri-net',
                        help='path of the exp')

    # Step size.
    parser.add_argument('--sample_step', type=int, default=1000,
                        help='frequency of saving visualization samples, default = 500')
    parser.add_argument('--model_valid_step', type=int, default=1000, help='frequency of validation')
    parser.add_argument('--lr_update_step', type=int, default=1000, help='frequency of learning rate update')

    # Testing configuration.
    parser.add_argument('--test_model_path', type=str, default=None, help='path of the models')

    # Miscellaneous.
    parser.add_argument('--use_wandb', type=str2bool, default=True)
    parser.add_argument('--use_gpu', type=str2bool, default=True, help='whether to run on the GPU')
    
    args = parser.parse_args()
    main(args)