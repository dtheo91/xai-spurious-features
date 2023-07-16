import wandb
import torch
import os
import shutil
import datetime
import numpy as np
import matplotlib.pyplot as plt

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
        exp_name = exp_configs.exp_name + "_" + exp_configs.containment_details + "_" + "Softmax-" + str(exp_configs.use_softmax) + "_" + str(current_time)[:-7]
        exp_name += f"-{exp_configs.dataset}"
        exp_name += f"-bs={exp_configs.batch_size}"
        exp_name += f"-lr={exp_configs.lr}"
        exp_name += f"-weight_decay={exp_configs.weight_decay}"

    if exp_configs.exp_name == "bcos-resnet":
        exp_name = exp_configs.exp_name + "_" + exp_configs.containment_details + "_" + "Softmax-" + str(exp_configs.use_softmax) + "_" + str(current_time)[:-7]
        exp_name += f"-{exp_configs.dataset}"
        exp_name += f"-bs={exp_configs.batch_size}"
        exp_name += f"-lr={exp_configs.lr}"
        exp_name += f"-weight_decay={exp_configs.weight_decay}"

    if exp_configs.exp_name == "bagnet":
        exp_name = exp_configs.exp_name + "_" + exp_configs.containment_details + "_" + "Softmax-" + str(exp_configs.use_softmax) + "_" + str(current_time)[:-7]
        exp_name += f"-{exp_configs.dataset}"
        exp_name += f"-bs={exp_configs.batch_size}"
        exp_name += f"-lr={exp_configs.lr}"
        exp_name += f"-weight_decay={exp_configs.weight_decay}"
    
    if exp_configs.exp_name == "cam":
        exp_name = exp_configs.exp_name + "_" + exp_configs.containment_details + "_" + "Softmax-" + str(exp_configs.use_softmax) + "_" + str(current_time)[:-7]
        exp_name += f"-{exp_configs.dataset}"
        exp_name += f"-bs={exp_configs.batch_size}"
        exp_name += f"-lr={exp_configs.lr}"
        exp_name += f"-weight_decay={exp_configs.weight_decay}"

    if exp_configs.exp_name == "calm":
        exp_name = exp_configs.exp_name + "_" + exp_configs.containment_details + "_" + "Softmax-" + str(exp_configs.use_softmax) + "_" + str(current_time)[:-7]
        exp_name += f"-{exp_configs.dataset}"
        exp_name += f"-bs={exp_configs.batch_size}"
        exp_name += f"-lr={exp_configs.lr}"
        exp_name += f"-weight_decay={exp_configs.weight_decay}"

    if exp_configs.exp_name == "attri-net":
        exp_name = exp_configs.exp_name + "_" + exp_configs.containment_details + "_" + str(current_time)[:-7]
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

def save_batch(img_batch, label_batch, pred_batch=None, out_dir=''):

    vmax = np.abs(img_batch).flatten().max()
    vmin = np.abs(img_batch).flatten().min()

    cols = int(img_batch.shape[0] / 2)
    rows = 2
    figure = plt.figure(figsize=(5*cols, 3*rows))

    for i in range(1, cols * rows + 1):
        img = img_batch[i-1]
        label = label_batch[i-1]
        figure.add_subplot(rows, cols, i)
        title = 'label: ' + str(label)
        if pred_batch is not None:
            pred = pred_batch[i-1]
            title = title + '  pred: '+ str(pred.squeeze())[:4]
        plt.title(title)
        plt.axis("off")
        plt.imshow(img.squeeze(), cmap="gray", vmin=vmin, vmax=vmax)

    plt.savefig(out_dir, bbox_inches='tight')

def save_masks(input_batch, mask_batch, dest_batch, label_batch, pred_batch, num_masks, disease_class, out_dir, scale_intensity=True):

    ## we only save part of the batch, here 4 samples
    #rows = 4
    rows = input_batch.size(0)
    ## for each row, input image, mask1, mask2,..., dest image.
    cols = num_masks + 2
    figure = plt.figure(figsize=(3*cols, 3*rows))

    i = 1
    for sample_idx in range(0, rows):
        input = input_batch[sample_idx]
        label = label_batch[sample_idx]
        pred = pred_batch[sample_idx]
        figure.add_subplot(rows, cols, i)
        plt.title(label.numpy())
        plt.axis("off")
        plt.imshow(input.squeeze(), cmap="gray")
        # plt.imshow(input.squeeze(), cmap="gray",vmin=0, vmax=255)
        i = i + 1
        mask = mask_batch[sample_idx]
        for j in np.arange(num_masks):
            img = mask[j]
            if scale_intensity:
                '''
                output masks have value between -2 to 2, therefore here devide 4 and plus 0.5 to change 
                the value range to (0,1). then change to range (0,255)
                '''
                img = -img / 4.0 + 0.5
                img = (img * 255).type(torch.int)
            figure.add_subplot(rows, cols, i)
            plt.title(disease_class[j][:4] + ': ' + str(int(label[j].numpy())) + ', pred: ' + str(float(pred[j].numpy()))[:4])
            plt.axis("off")
            plt.imshow(img.squeeze(), cmap="gray", vmin=0, vmax=255)
            i = i + 1

        dest = dest_batch[sample_idx]
        figure.add_subplot(rows, cols, i)
        plt.title('dest')
        plt.axis("off")
        plt.imshow(dest.squeeze(), cmap="gray")
        i = i + 1

    # plt.savefig('test.png')
    plt.savefig(out_dir)

def save_batch_with_pred(img_batch, label_batch, pred_batch, out_dir):
    figure = plt.figure(figsize=(20, 6))
    # cols, rows = 4,1
    cols = img_batch.size(0)
    rows = 1
    for i in range(1, cols * rows + 1):
        img = img_batch[i-1]
        label = label_batch[i-1].numpy().squeeze()
        pred = pred_batch[i-1].numpy().squeeze()
        figure.add_subplot(rows, cols, i)
        # 'this is a xlabel\n(with newlines!)'
        str1 = 'True: '
        for i in range(len(label)):
            str1 = str1 + "    " + str(label[i])
        str2 = 'Pred: '
        for i in range(len(pred)):
            str2 = str2 + "  " + str(pred[i])[:4]
        # title = str(trunc(label.numpy(), decs=2))+ '\n' + str(trunc(pred.numpy(), decs=2))
        # plt.title(label.numpy() )
        title = str1 + '\n' + str2
        plt.title(title)
        plt.axis("off")
        plt.imshow(img.squeeze(), cmap="gray")
    plt.savefig(out_dir)