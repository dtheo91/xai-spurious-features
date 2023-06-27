import wandb
import torch
import os
import shutil
import datetime

############################################################################################################
############################################################################################################
############################################################################################################
# Helper Functions

def print_network(model):
    """
    Prints the network architecture and the number of parameters in the model.

    Parameters:
    - model: The network model.

    Returns:
    - None
    """
    num_params = 0
    for p in model.parameters():
        num_params += p.numel()
    print(model)
    print("The number of parameters: {}".format(num_params))

def logscalar(name, value):
    """
    Logs a scalar value to the logging backend (e.g., Weights & Biases).

    Parameters:
    - name (str): The name of the scalar value.
    - value: The scalar value to be logged.

    Returns:
    - None
    """
    wandb.log({name: value})

def to_numpy(tensor):
    """
    Converting tensor to numpy.

    Parameters:
    - tensor: torch.Tensor

    Returns:
    - Tensor converted to numpy.
    """
    if not isinstance(tensor, torch.Tensor):
        return tensor
    return tensor.detach().cpu().numpy()

############################################################################################################
############################################################################################################
############################################################################################################
# Setup Experiment

def create_expname(exp_configs):
    """
    Creates an experiment name based on the provided experiment configurations.

    Parameters:
    - exp_configs: An object containing experiment configurations.

    Returns:
    - exp_name (str): The generated experiment name.
    """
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
    """
    Initializes the experiment by creating necessary directories and setting up experiment paths.

    Parameters:
    - exp_configs: An object containing experiment configurations.

    Returns:
    - None
    """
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