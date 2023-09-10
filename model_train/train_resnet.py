import os
import argparse
import wandb

#internal imports
from utils.data_utils import CheXpertDataModule
from utils.train_utils import init_experiment
from solvers.resnet_solver import resnet_solver

def main(args):
    """
    Main function to perform the desired operations such as training/test or evaluate explanations 
    based on the provided arguments.

    Parameters:
    - args (argparse.Namespace): Configuration object containing the script arguments.
    """
    args.which_model = args.exp_name
    #########################################################################################################################
    ######################### Setup Datamodule ##############################################################################
    # Create the datamodule
    datamodule = CheXpertDataModule({"dataset_dir": args.dataset_dir, "train_diseases": ["Cardiomegaly"], "data_aug": args.data_aug_train}, img_size=args.image_size, seed=42)
    data_train, data_val, data_test = datamodule.setup(output=True)

    ##############################################################################################################################
    ######################### Setup Dataloaders ##################################################################################
    if args.mode == "train" or args.mode == "test" or args.mode == "test_norm":
        data_loader = {}
        data_loader["train"] = datamodule.train_dataloader(batch_size=args.batch_size, shuffle=True)
        data_loader["valid"] = datamodule.valid_dataloader(batch_size=args.batch_size, shuffle=False)
        data_loader["test"] = datamodule.test_dataloader(batch_size=args.batch_size, shuffle=False)

        ######################### Setup Norm Dataloader #########################################################################
        if args.mode == "test_norm":
            datamodule_norm = CheXpertDataModule({"dataset_dir": args.dataset_dir_nocont, "train_diseases": ["Cardiomegaly"], "data_aug": False}, img_size=args.image_size, seed=42)
            datamodule_norm.setup()
            test_loaders_tag0 = datamodule_norm.test_dataloader(batch_size=args.batch_size, shuffle=False)

    else:
        data_loader = {}
        data_loader["train"] = datamodule.train_dataloader(batch_size=args.batch_size, shuffle=True)
        data_loader["valid"] = datamodule.valid_dataloader(batch_size=1, shuffle=False)
        data_loader["test"] = datamodule.test_dataloader(batch_size=1, shuffle=False)

        ######################### Setup Norm Dataloader #########################################################################
        datamodule_norm = CheXpertDataModule({"dataset_dir": args.dataset_dir_nocont, "train_diseases": ["Cardiomegaly"], "data_aug": False}, img_size=args.image_size, seed=42)
        datamodule_norm.setup()
        test_loaders_tag0 = datamodule_norm.test_dataloader(batch_size=1, shuffle=False)

    #########################################################################################################################
    ######################### Setup Wandb ###################################################################################
    if args.use_wandb:
        os.environ["WANDB__SERVICE_WAIT"] = "300"
        os.environ["WANDB_DIR"] = '../wandb'
        os.environ['WANDB_CONFIG_DIR'] = '../wandb/.config'
        if args.wandb_id is not None:
            wandb.init(id=args.wandb_id, resume='allow', project="master_thesis")

    #########################################################################################################################
    ######################### Start #########################################################################################
    if args.mode == "train":
        init_experiment(args)
        solver = resnet_solver(args, data_loader=data_loader)
        if args.use_wandb:
            if args.wandb_id is None: 
                wandb.init(id = wandb.util.generate_id(), project="master_thesis", config={"architecture": args.which_model}, name="Train: " + solver.exp_name)
                config = wandb.config
                config.id = wandb.run.id
                wandb.run.save()
            table_stat = wandb.Table(columns=["Number Datapoints", "Positive Cases", "Negative Cases", 
                                         "Positive ctm ratio", "Negative ctm ratio"],  
                            data=[data_train, data_val, data_test])
            
            wandb.log({"DataSet Statistics": table_stat})
        print('start training...')
        solver.train_and_evaluate_epochs()
        print('finish training!')

    if args.mode == 'test':
        solver = resnet_solver(args, data_loader=data_loader)
        if args.use_wandb and args.wandb_id is None: 
            wandb.init(id = wandb.util.generate_id(), project="master_thesis", name="Test: " + solver.model_path)
        print('start testing....')
        solver.test_epochs()
        print('finish test!')

    if args.mode == 'test_norm':
        args.mode = "test"
        solver = resnet_solver(args, data_loader=data_loader)
        if args.use_wandb and args.wandb_id is None: 
            wandb.init(id = wandb.util.generate_id(), project="master_thesis", name="Test_Norm: " + solver.model_path)
        print('start testing....')
        solver.test_epochs(norm_dataloader=test_loaders_tag0)
        print('finish test!')

    if args.mode == "attribution":
        args.mode = "test"
        solver = resnet_solver(args, data_loader=data_loader)
        if args.use_wandb and args.wandb_id is None: 
            wandb.init(id = wandb.util.generate_id(), project="master_thesis", name="Attribution: " + args.attr_method + "-Samples: " + str(args.num_attr_samples) + "-" + solver.model_path)
        print('start attribution....')
        solver.set_explainer(args.attr_method)
        solver.evaluate_attribution(num_samples=args.num_attr_samples, norm_dataloader=test_loaders_tag0, 
                                   name=args.attr_method, type=args.contamination_type, font_path=args.font_path, visual_threshold=args.visual_threshold, randomize=args.randomization)
        print('finished attribution!')

    if args.mode == "count_samples":
        args.mode = "test"
        solver = resnet_solver(args, data_loader=data_loader)
        if args.use_wandb and args.wandb_id is None: 
            wandb.init(id = wandb.util.generate_id(), project="master_thesis", name="Count Samples: " + solver.model_path)
        print('count samples using sampling policy ... ')
        solver.attribution_samples(norm_dataloader=test_loaders_tag0)
        print('finished!')

    if args.mode == "create_images":
        args.mode = "test"
        solver = resnet_solver(args, data_loader=data_loader)
        if args.use_wandb and args.wandb_id is None: 
            wandb.init(id = wandb.util.generate_id(), project="master_thesis", name="Attribution: " + args.attr_method + "-Samples: " + str(args.num_attr_samples) + "-" + solver.model_path)
        print('start creating images....')
        solver.set_explainer(args.attr_method)
        solver.create_images(num_samples=args.num_attr_samples, norm_dataloader=test_loaders_tag0, 
                                   name=args.attr_method, type=args.contamination_type, font_path=args.font_path, visual_threshold=args.visual_threshold)
        print('finished creating!')      

    if args.mode == "create_images_positives":
        args.mode = "test"
        solver = resnet_solver(args, data_loader=data_loader)
        if args.use_wandb and args.wandb_id is None: 
            wandb.init(id = wandb.util.generate_id(), project="master_thesis", name="Attribution: " + args.attr_method + "-Samples: " + str(args.num_attr_samples) + "-" + solver.model_path)
        print('start creating images....')
        solver.set_explainer(args.attr_method)
        solver.create_images_positives(num_samples=args.num_attr_samples, norm_dataloader=test_loaders_tag0, 
                                   name=args.attr_method, type=args.contamination_type)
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
    parser.add_argument('--exp_name', type=str, default='resnet', choices=['resnet', 'bcos-resnet', 'bagnet', 'cam', 'calm'])
    parser.add_argument('--containment_details', type=str, default='100%', choices=["100%", "75%", "50%", "25%", "10%", "5%", "1%", "0%"])
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'test', 'test_norm', 'attribution', 'count_samples', 'create_images', 'create_images_positives'])
    parser.add_argument('--use_softmax', type=str2bool, default=False)
    parser.add_argument('--data_aug_train', type=str2bool, default=False)
    parser.add_argument('--contamination_type', type=str, default="tag", choices=["tag", "stripe", "dark"])

    # Data configuration.
    parser.add_argument('--dataset', type=str, default='chexpert', choices=['chexpert', 'nih_chestxray', 'vindr_cxr'])
    parser.add_argument('--dataset_dir', type=str, default="/mnt/qb/work/baumgartner/bkc446/datasets/ContaminatedChestXRay/tag/degree1.0")
    parser.add_argument('--image_size', type=int, default=320, help='image resolution')
    parser.add_argument('--batch_size', type=int, default=32, help='mini-batch size')

    # Training configuration.
    parser.add_argument('--epochs', type=int, default=10, help='number of epochs to train for')
    parser.add_argument('--lr', type=float, default=1e-3, help='learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='weight decay')
    parser.add_argument('--manual_seed', type=int, default=42, help='set seed')
    parser.add_argument('--save_path', type=str, default='/mnt/qb/work/baumgartner/bkc446/experiments/resnet50', help='path of the exp')

    # Testing configuration.
    parser.add_argument('--test_model_path', type=str, default=None, help='path of the models')

    # Attribution configuration.
    parser.add_argument('--attr_method', type=str, default='gradient_methods')
    parser.add_argument('--dataset_dir_nocont', type=str, default="/mnt/qb/work/baumgartner/bkc446/datasets/ContaminatedChestXRay/tag/degree0.0")
    parser.add_argument('--num_attr_samples', type=int, default=25)
    parser.add_argument('--font_path', type=str, default="/mnt/qb/work/baumgartner/sun22/font/FreeMonoBold.ttf")
    parser.add_argument('--visual_threshold', type=float, default=0.1)
    parser.add_argument('--randomization', type=str2bool, default=False)

    # Miscellaneous.
    parser.add_argument('--use_wandb', type=str2bool, default=True)
    parser.add_argument('--wandb_id', type=str, default=None)
    parser.add_argument('--disable_tqdm', type=str2bool, default=True)
    parser.add_argument('--use_gpu', type=str2bool, default=True, help='whether to run on the GPU')

    args = parser.parse_args()
    main(args)
