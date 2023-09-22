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

def string_contains_any(string, substring_list):
    """
    Checks if a string contains any of the substrings in a list.
    """
    for substring in substring_list:
        if substring in string:
            return True
    return False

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

    if exp_configs.exp_name == "resnet" or exp_configs.exp_name == "bcos-resnet" or exp_configs.exp_name == "bagnet" or exp_configs.exp_name == "cam" or exp_configs.exp_name == "calm":
        exp_name = exp_configs.exp_name + "_" + exp_configs.containment_details + "_" + exp_configs.contamination_type + "_" + "Softmax-" + str(exp_configs.use_softmax) + "_DataAug-" + str(exp_configs.data_aug_train) + "_" + str(current_time)[:-7]
        exp_name += f"-{exp_configs.dataset}"
        exp_name += f"-bs={exp_configs.batch_size}"
        exp_name += f"-lr={exp_configs.lr}"
        exp_name += f"-epochs={exp_configs.epochs}"
        exp_name += f"-weight_decay={exp_configs.weight_decay}"

    if exp_configs.exp_name == "attri-net":
        exp_name = exp_configs.exp_name + "_" + exp_configs.containment_details + "_" + exp_configs.contamination_type +  "_DataAug-" + str(exp_configs.data_aug_train) + "_" + str(current_time)[:-7]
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
    exp_configs.save_path = os.path.join(exp_configs.save_path, exp_configs.contamination_type)
    if exp_configs.data_aug_train == True:
        exp_configs.save_path = os.path.join(exp_configs.save_path, "data_aug")
    else:
        exp_configs.save_path = os.path.join(exp_configs.save_path, "no_data_aug")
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
    """
    Save a batch of images with their corresponding labels and predictions (if available) in a single figure.

    Parameters:
    - img_batch (numpy.ndarray): The batch of images to be displayed and saved. It should have the shape (num_images, height, width).
    - label_batch (numpy.ndarray): The labels corresponding to each image in the batch. It should have the shape (num_images,).
    - pred_batch (numpy.ndarray or None): The predictions corresponding to each image in the batch (optional). It should have the same shape as label_batch. If not provided, the function will only display the true labels.
    - out_dir (str): The directory where the figure will be saved. If not specified, the figure will not be saved and will only be displayed.

    Note:
    - The function will arrange the images and their corresponding labels and predictions (if available) in a grid format.
    - If pred_batch is provided, the function will display both true labels and predicted labels in the format "label: true_label  pred: predicted_label" on each image.
    - The color map used for displaying grayscale images is "gray".
    - The range of pixel values for normalization (vmin and vmax) is calculated based on the batch of images to ensure consistent visualization.
    - If out_dir is specified, the figure will be saved as an image in the provided directory with the specified filename.

    Returns:
    - None
    """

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
    """
    Save a batch of images, masks, and their corresponding destinations along with label and prediction information.

    Parameters:
    - input_batch (torch.Tensor): The batch of input images to be displayed and saved. It should have the shape (batch_size, height, width).
    - mask_batch (torch.Tensor): The batch of masks to be displayed and saved. It should have the shape (batch_size, num_masks, height, width).
    - dest_batch (torch.Tensor): The batch of destination images to be displayed and saved. It should have the shape (batch_size, height, width).
    - label_batch (torch.Tensor): The labels corresponding to each sample in the batch. It should have the shape (batch_size, num_masks).
    - pred_batch (torch.Tensor): The predictions corresponding to each sample in the batch. It should have the same shape as label_batch.
    - num_masks (int): The number of masks in the mask_batch for each sample.
    - disease_class (list of str): A list containing the names of disease classes corresponding to each mask in mask_batch.
    - out_dir (str): The directory where the figure will be saved.
    - scale_intensity (bool): A flag to indicate whether to scale the intensity of the masks to the range (0, 255). Default is True.

    Note:
    - The function will arrange the images and their corresponding masks and destination images in a grid format.
    - The input images, masks, and destination images are displayed in separate rows for each sample.
    - The labels and predictions for each mask are displayed on top of their respective masks in the format "disease_class: label, pred: prediction" if scale_intensity is True.
    - The color map used for displaying grayscale images is "gray".
    - If scale_intensity is True, the masks will be scaled to the range (0, 255) for visualization.

    Returns:
    - None
    """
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
    """
    Save a batch of images with their corresponding true labels and predicted labels in a single figure.

    Parameters:
    - img_batch (torch.Tensor): The batch of images to be displayed and saved. It should have the shape (batch_size, height, width).
    - label_batch (torch.Tensor): The true labels corresponding to each image in the batch. It should have the shape (batch_size, num_labels).
    - pred_batch (torch.Tensor): The predicted labels corresponding to each image in the batch. It should have the same shape as label_batch.
    - out_dir (str): The directory where the figure will be saved.

    Note:
    - The function will arrange the images and their corresponding true labels and predicted labels in a row-wise format.
    - Each image is displayed along with its true labels and predicted labels as the title of the image.
    - The color map used for displaying grayscale images is "gray".
    - The true labels and predicted labels are displayed in separate lines, where each line corresponds to a different label in the format "True: label1    label2 ..." and "Pred: pred1  pred2 ...".

    Returns:
    - None
    """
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