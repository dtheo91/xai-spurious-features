import os
import wandb
import argparse

from utils.data_utils import CheXpertDataModule
from utils.train_utils import init_experiment
from utils.attribution_utils import create_tag

from solvers.attrinet_solver import task_switch_solver


def main(args):
    """
    Main function to perform the desired operations such as training/test or evaluate explanations 
    based on the provided arguments.

    Parameters:
    - args (argparse.Namespace): Configuration object containing the script arguments.
    """
    ########################################################################################################################
    ######################### Setup Datamodule ##############################################################################
    ########################################################################################################################
    datamodule = CheXpertDataModule({"dataset_dir": args.dataset_dir, "train_diseases": ["Cardiomegaly"], "data_aug": args.data_aug_train}, img_size=args.image_size, seed=42)
    data_train, data_val, data_test = datamodule.setup(output=True)

    ########################################################################################################################
    ######################### Setup Dataloaders ##################################################################################
    ########################################################################################################################
    # Create the data loaders for training and testing
    data_loader = {}
    if args.mode == "train" or args.mode == "test" or args.mode == "test_norm":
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

        ######################### Setup Norm Dataloader #########################################################################
        if args.mode == "test_norm":
            datamodule = CheXpertDataModule({"dataset_dir": args.dataset_dir_nocont, "train_diseases": ["Cardiomegaly"], "data_aug": False}, img_size=args.image_size, seed=42)
            datamodule.setup()
            test_loaders_tag0 = datamodule.test_dataloader(batch_size=args.batch_size, shuffle=False)

    else:
        train_loaders = datamodule.single_disease_train_dataloaders(batch_size=args.batch_size, shuffle=True)
        vis_dataloaders = datamodule.single_disease_vis_dataloaders(batch_size=4, shuffle=False)
        valid_loader = datamodule.valid_dataloader(batch_size=1, shuffle=False)
        test_loader = datamodule.test_dataloader(batch_size=1, shuffle=False)

        data_loader['train_pos'] = train_loaders['pos']
        data_loader['train_neg'] = train_loaders['neg']
        data_loader['vis_pos'] = vis_dataloaders['pos']
        data_loader['vis_neg'] = vis_dataloaders['neg']
        data_loader['valid'] = valid_loader
        data_loader['test'] = test_loader

        ######################### Setup Norm Dataloader #########################################################################
        datamodule = CheXpertDataModule({"dataset_dir": args.dataset_dir_nocont, "train_diseases": ["Cardiomegaly"], "data_aug": False}, img_size=args.image_size, seed=42)
        datamodule.setup()
        test_loaders_tag0 = datamodule.test_dataloader(batch_size=1, shuffle=False)

    #########################################################################################################################
    ######################### Setup Wandb ###################################################################################
    if args.use_wandb:
        os.environ["WANDB__SERVICE_WAIT"] = "300"
        os.environ["WANDB_DIR"] = '../wandb'
        os.environ['WANDB_CONFIG_DIR'] = '../wandb/.config'
        if args.wandb_id is not None:
            wandb.init(id=args.wandb_id, resume='allow', project="master_thesis")

    #########################################################################################################################s
    ######################### Start #########################################################################################
    if args.mode == "train":
        init_experiment(args)
        solver = task_switch_solver(args, data_loader=data_loader)
        if args.use_wandb: 
            if args.wandb_id is None: 
                wandb.init(id = wandb.util.generate_id(), project="master_thesis", config={"architecture": "Attri"}, name="Train: " + solver.exp_name)
                config = wandb.config
                config.id = wandb.run.id
                wandb.run.save()
            table_stat = wandb.Table(columns=["Number Datapoints", "Positive Cases", "Negative Cases", 
                                         "Positive ctm ratio", "Negative ctm ratio"],  
                            data=[data_train, data_val, data_test])
            
            wandb.log({"DataSet Statistics": table_stat}, step=0)
        print('start training...')
        solver.train()
        print('finish training!')

    if args.mode == 'test_norm':
        args.mode = "test"
        solver = task_switch_solver(args, data_loader=data_loader)
        if args.use_wandb and args.wandb_id is None: 
            wandb.init(id = wandb.util.generate_id(), project="master_thesis", name="Test_Norm: " + solver.model_path)
        print('start testing....')
        solver.test(norm_dataloader=test_loaders_tag0)
        print('finish test!')

    if args.mode == "test":
        solver = task_switch_solver(args, data_loader=data_loader)
        if args.use_wandb and args.wandb_id is None: 
            wandb.init(id = wandb.util.generate_id(), project="master_thesis", name="Test: " + solver.model_path)
        print('start testing....')
        solver.test()
        print('finish test!')

    if args.mode == "attribution":
        args.mode = "test"
        solver = task_switch_solver(args, data_loader=data_loader) 
        if args.use_wandb and args.wandb_id is None: 
            wandb.init(id = wandb.util.generate_id(), project="master_thesis", name="Attribution: " + "-Samples: " + str(args.num_attr_samples) + "-" + solver.model_path)
        print('start attribution....')
        solver.evaluate_attribution(num_samples=args.num_attr_samples, norm_dataloader=test_loaders_tag0, name="Attri-Net", 
                                    type=args.contamination_type, font_path=args.font_path, visual_threshold=args.visual_threshold, randomize=args.randomization)
        print('finish attribution!')

    if args.mode == "count_samples":
        args.mode = "test"
        solver = task_switch_solver(args, data_loader=data_loader)
        if args.use_wandb and args.wandb_id is None: 
            wandb.init(id = wandb.util.generate_id(), project="master_thesis", name="Count Samples: " + solver.model_path)
        print('count samples using sampling policy ... ')
        solver.attribution_samples(norm_dataloader=test_loaders_tag0)
        print('finished!')

    if args.mode == "create_images":
        args.mode = "test"
        solver = task_switch_solver(args, data_loader=data_loader)
        if args.use_wandb and args.wandb_id is None: 
            wandb.init(id = wandb.util.generate_id(), project="master_thesis", name="Create: " + args.attr_method + "-Samples: " + str(args.num_attr_samples) + "-" + solver.model_path)
        print('start creating images....')
        solver.create_images(num_samples=args.num_attr_samples, norm_dataloader=test_loaders_tag0, 
                                type=args.contamination_type)
        print('finished creating!')      

    if args.mode == "create_images_positives":
        args.mode = "test"
        solver = task_switch_solver(args, data_loader=data_loader)
        if args.use_wandb and args.wandb_id is None: 
            wandb.init(id = wandb.util.generate_id(), project="master_thesis", name="Create: " + args.attr_method + "-Samples: " + str(args.num_attr_samples) + "-" + solver.model_path)
        print('start creating images....')
        solver.create_images_positives(num_samples=args.num_attr_samples, norm_dataloader=test_loaders_tag0)
        print('finished creating!')   

def str2bool(v):
    """
    Convert a string representation of a boolean value to its corresponding boolean value.

    Parameters:
    - v (str): The string representation of the boolean value.

    Returns:
    - bool: The boolean value.

    """
    return v.lower() in ('true')

if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser()

    # Experiment configuration.
    parser.add_argument('--debug', type=str2bool, default=False,
                        help='if true, will automatically set d_iters = 1, set savefrequency=1, easy to run all train step for functional test')
    parser.add_argument('--exp_name', type=str, default='attri-net')
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'test', 'test_norm', 'attribution', 'count_samples', 'create_images', 'create_images_positives'])
    parser.add_argument('--containment_details', type=str, default='100%', choices=["100%", "75%", "50%", "25%", "10%", "5%", "1%", "0%"])
    parser.add_argument('--data_aug_train', type=str2bool, default=True)
    parser.add_argument('--contamination_type', type=str, default="tag", choices=["tag", "stripe", "dark"])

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

    # Attribution configuration.
    parser.add_argument('--dataset_dir_nocont', type=str, default="/mnt/qb/work/baumgartner/bkc446/datasets/ContaminatedChestXRay/tag/degree0.0")
    parser.add_argument('--num_attr_samples', type=int, default=25)
    #parser.add_argument('--attr_sign', type=str, default="positive")
    parser.add_argument('--font_path', type=str, default="/mnt/qb/work/baumgartner/sun22/font/FreeMonoBold.ttf")
    #parser.add_argument('--feature_ratio', type=float, default=None)
    parser.add_argument('--visual_threshold', type=float, default=0.1)
    parser.add_argument('--randomization', type=str2bool, default=False)

    # Miscellaneous.
    parser.add_argument('--use_wandb', type=str2bool, default=True)
    parser.add_argument('--wandb_id', type=str, default=None)
    parser.add_argument('--disable_tqdm', type=str2bool, default=True)
    parser.add_argument('--use_gpu', type=str2bool, default=True, help='whether to run on the GPU')
    
    args = parser.parse_args()
    main(args)