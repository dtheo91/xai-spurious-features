import torch
from torchvision import transforms
import numpy as np
import io
from scipy.ndimage import gaussian_filter

from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont

from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt

##########################################
##########################################
# Helper Functions

def replace_relu(module, name):
    '''
    Recursively put desired batch norm in nn.module module.
    set module = net to start code.
    '''
    # go through all attributes of module nn.module (e.g. network or layer) and put batch norms if present
    for attr_str in dir(module):
        target_attr = getattr(module, attr_str)
        if type(target_attr) == torch.nn.ReLU:
            print('replaced: ', name, attr_str)
            new_relu = torch.nn.ReLU(inplace=False)
            setattr(module, attr_str, new_relu)

    # iterate through immediate child modules. Note, the recursion is done by our code no need to use named_modules()
    for name, immediate_child_module in module.named_children():
        replace_relu(immediate_child_module, name)

def extend_channels(img): #put in utils
    """
    Extend the channels of an image.

    This method takes a single-channel image and replicates it across the channel dimension to create a 3-channel image.
    The pixel values are then normalized between 0 and 1.

    Parameters:
    - img (torch.Tensor): Single-channel image tensor.

    Returns:
    - torch.Tensor: Extended 3-channel image tensor.
    """
    #img = img.repeat(1, 3, 1, 1)
    #img = img - torch.min(img)
    #img = img / torch.max(img)
    return torch.cat((img, 1-img), dim=1)

###############################################
############# Confounder ######################

def create_tag(path):
    """
    Creates a tag image with a specified font and text.

    Parameters:
    - path (str): The path to the TrueType font file (.ttf).

    Returns:
    - mask (numpy.ndarray): A binary mask representing the tag image, with text in black and background in white.
    """
    white_board = Image.fromarray(np.ones((320, 320))*255)
    I1 = ImageDraw.Draw(white_board)
    myFont = ImageFont.truetype(path, 18)
    I1.text((20, 280), "CXR-ROOM1", font=myFont, fill=(0))
    # white_board.show()
    mask = np.array(white_board)
    mask = 1 - mask/255
    return mask

def create_stripe():
    """
    Creates a stripe image with a specified font and text.

    Parameters:
    - path (str): The path to the TrueType font file (.ttf).

    Returns:
    - mask (numpy.ndarray): A binary mask representing the stripe image, with text in black and background in white.
    """
    white_board = Image.fromarray(np.ones((320, 320))*255)
    mask = np.array(white_board)
    mask[:, 20:25] = 0
    mask[:, -25:-20] = 0  
    mask = 1 - mask/255
    return mask

def create_obstruction():
    """
    Creates an obstruction image with a specified font and text.

    Parameters:
    - path (str): The path to the TrueType font file (.ttf).

    Returns:
    - mask (numpy.ndarray): A binary mask representing the obstruction image, with text in black and background in white.
    """
    white_board = Image.fromarray(np.ones((320, 320))*255)
    draw = ImageDraw.Draw(white_board)
    draw.polygon(((0, 320), (320, 320), (320, 280), (0, 310)), fill=(0))
    mask = np.array(white_board)
    mask = 1 - mask/255
    return mask

def expanded_confounder_pixel(confounder):
    """
    Expands a confounder mask by applying Gaussian filtering and thresholding.

    Parameters:
    - confounder (numpy.ndarray): The original confounder mask as a NumPy array.

    Returns:
    - expanded_mask (numpy.ndarray): The expanded confounder mask with Gaussian filtering and thresholding applied.
    """
    expanded_mask = gaussian_filter(confounder, 5.0)
    expanded_mask[expanded_mask < 0.1] = 0
    expanded_mask[expanded_mask != 0] = 1

    return expanded_mask

def expanded_confounder_grid(type, size=16):
    """
    Generates an expanded confounder mask grid based on the given type and size.

    Parameters:
    - type (str): The type of confounder grid to generate. Valid values are "tag", "stripe", or "obstruction".
    - size (int): The size of the grid. Default is 16.

    Returns:
    - mask (numpy.ndarray): The expanded confounder mask grid as a NumPy array.
    """
    if type == "tag":
        if size == 16:
            grid = create_grid(size)
            mask = np.zeros((320, 320), dtype=int)
            row_indices, col_indices = np.where(np.isin(grid, [225,226,227,228,229]))

            mask[row_indices, col_indices] = 1
        if size == 10:
            grid = create_grid(size)
            mask = np.zeros((320, 320), dtype=int)
            row_indices, col_indices = np.where(np.isin(grid, [80,81,82,83,
                                                            90,91,92,93]))
            mask[row_indices, col_indices] = 1
    if type == "stripe":
        if size == 16:
            grid = create_grid(size)
            mask = np.zeros((320, 320), dtype=int)
            row_indices, col_indices = np.where(np.isin(grid, [1, 17, 33, 49, 65, 81, 97, 113, 129, 145, 161, 177, 193, 209, 225, 
                                                   241, 257, 273, 289, 305, 14, 30, 46, 62, 78, 94, 110, 126, 142, 158, 
                                                   174, 190, 206, 222, 238, 254, 270, 286, 302, 318]))

            mask[row_indices, col_indices] = 1
        if size == 10:
            grid = create_grid(size)
            mask = np.zeros((320, 320), dtype=int)
            row_indices, col_indices = np.where(np.isin(grid, [0, 10, 20, 30, 40, 50, 60, 70, 80, 90,
                                                   9, 19, 29, 39, 49, 59, 69, 79, 89, 99,]))
            mask[row_indices, col_indices] = 1
    if type == "obstruction":
        if size == 16:
            grid = create_grid(size)
            mask = np.zeros((320, 320), dtype=int)
            row_indices, col_indices = np.where(np.isin(grid, [229,230,231,232,233,234,235,236,237,238, 239,
                                                                240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250,
                                                                251, 252, 253, 254, 255]))

            mask[row_indices, col_indices] = 1
        if size == 10:
            grid = create_grid(size)
            mask = np.zeros((320, 320), dtype=int)
            row_indices, col_indices = np.where(np.isin(grid, [87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99]))
            mask[row_indices, col_indices] = 1

    return mask

def create_grid(size=16):
    """
    Creates a grid pattern mask.

    Returns:
    - own_mask (numpy.ndarray): The grid pattern mask as a NumPy array, where each cell is assigned a unique value.
    """
    image_width = 320
    image_height = 320
    grid_size = size

    own_mask = np.zeros((image_height, image_width), dtype=int)

    cube_width = image_width // grid_size
    cube_height = image_height // grid_size

    for y in range(grid_size):
        for x in range(grid_size):
            cube_x = x * cube_width
            cube_y = y * cube_height
            own_mask[cube_y:cube_y+cube_height, cube_x:cube_x+cube_width] = y * grid_size + x

    return own_mask

#####################################################
################ Get Attributions ###################

def get_attribution(explainer, random_explainer, spu_img, norm_img, 
                    target_label_spu, target_label_norm, target_label_spu_random):
    """
    Retrieves attributions for different images using the specified explainers.

    Parameters:
    - explainer: The explainer object used to calculate attributions for the spu_img and norm_img.
    - random_explainer: The explainer object used to calculate attributions for the spu_img.
    - spu_img: The image for which attributions will be calculated using the explainer and random_explainer.
    - norm_img: The image for which attributions will be calculated using the explainer.

    Returns:
    - spu_attr: The attributions calculated using the explainer for the spu_img.
    - norm_attr: The attributions calculated using the explainer for the norm_img.
    - spu_attr_random: The attributions calculated using the random_explainer for the spu_img.
    """
    spu_attr = explainer.get_attributions(spu_img, target_label_spu)
    norm_attr = explainer.get_attributions(norm_img, target_label_norm)
    spu_attr_random = random_explainer.get_attributions(spu_img, target_label_spu_random)

    return spu_attr, norm_attr, spu_attr_random

def get_attribution_DTD(explainer, spu_img, norm_img, act_store_model, act_store_model_random,
                        num_output):
    """
    Retrieves Deep Taylor Decomposition (DTD) attributions for different images using the specified explainers.

    Parameters:
    - explainer: The explainer object used to calculate DTD attributions.
    - spu_img: The image for which DTD attributions will be calculated using the explainer and act_store_model.
    - norm_img: The image for which DTD attributions will be calculated using the explainer and act_store_model.
    - act_store_model: The activation storage model used to obtain module stack and output for spu_img and norm_img.
    - act_store_model_random: The activation storage model used to obtain module stack and output for spu_img.

    Returns:
    - spu_attr: The DTD attributions calculated using the explainer for spu_img.
    - norm_attr: The DTD attributions calculated using the explainer for norm_img.
    - spu_attr_random: The DTD attributions calculated using the explainer for spu_img with random_explainer.
    """
    module_stack, output = act_store_model(spu_img)
    spu_attr = explainer(module_stack, output, num_output, "resnet").squeeze(0).numpy()
    module_stack, output = act_store_model(norm_img)
    norm_attr = explainer(module_stack, output, num_output, "resnet").squeeze(0).numpy()
    module_stack, output = act_store_model_random(spu_img)
    spu_attr_random = explainer(module_stack, output, num_output, "resnet").squeeze(0).numpy() 

    return spu_attr, norm_attr, spu_attr_random

###########################################
################ Visual ###################

def create_visual(visual, clip=None, smooth=None):
    """
    Creates a visual representation of the input with optional smoothing and clipping.

    Parameters:
    - visual (numpy.ndarray): The input visual representation as a NumPy array.
    - clip (float or None): The value used to clip the visual representation. If None, no clipping is applied.
    - smooth (float or None): The standard deviation used for Gaussian smoothing. If None, no smoothing is applied.

    Returns:
    - visual (numpy.ndarray): The modified visual representation after applying smoothing, clipping, and normalization.
    """
    if smooth is not None:
        visual = gaussian_filter(visual, 5.0)
    if clip is not None:
        perc = np.percentile(visual, 99.0)
        if perc != 0:
            visual = visual / perc
    else:
        maxi = np.max(visual)
        if maxi != 0:
            visual = visual / maxi
    return np.clip(visual, 0, clip)

def normalize(mask):
    """
    Normalize the values in the input mask array.

    Parameters:
    - mask (numpy.ndarray): The input mask array.

    Returns:
    - normalized_mask (numpy.ndarray): The normalized mask array.
    """
    perc = np.percentile(np.abs(mask), 99.0)
    if perc != 0:
        mask = mask / perc
    else:
        if np.max(np.abs(mask)) != 0:
            mask = mask / np.max(np.abs(mask))

    return mask

##########################################
################ Masks ###################

def create_sparse_mask(mask, cutoff):
    """
    Creates a sparse mask by preserving only the important features based on a specified ratio.

    Parameters:
    - mask (numpy.ndarray): The input mask as a NumPy array.
    - ratio (float): The ratio of important features to preserve. Value should be between 0 and 1.

    Returns:
    - important_features (numpy.ndarray): The sparse mask with important features preserved, represented as a binary array.
    """
    mask_norm = torch.from_numpy(mask)

    # Sort the values in descending order
    flattened = mask_norm.flatten()
    sort = torch.sort(flattened, descending=True)
    sorted_indices = sort.indices[:cutoff]
    sorted_values = sort.values[:cutoff]

    sorted_indices = sorted_indices[sorted_values <= 1e-20]

    # Compute the threshold value
    #cutoff = int(len(sorted_indices) * ratio)
    #threshold_value = flattened[sorted_indices[cutoff]]

    #important_features = torch.where(mask_norm >= threshold_value, mask_norm, torch.zeros_like(mask_norm))

    # Create a new tensor with all zeros
    important_features = torch.zeros_like(mask_norm)

    # Set the top cutoff largest values to 1
    important_features.flatten()[sorted_indices] = 1

    # Reshape the tensor to its original shape if needed
    important_features = important_features.reshape(mask_norm.shape)
    #important_features[important_features < 1e-8] = 0 # Essentially zero but floating point errors
    #important_features[important_features >= 1e-8] = 1

    return important_features.squeeze(0).numpy()

def create_calibrated_sparse_mask(mask, num_superpixels):
    """
    Creates a calibrated sparse mask by preserving only the important features based on the specified number of superpixels.

    Parameters:
    - mask (numpy.ndarray): The input mask as a NumPy array.
    - num_superpixels (int): The number of superpixels to preserve as important features.

    Returns:
    - important_features (numpy.ndarray): The calibrated sparse mask with important features preserved, represented as a binary array.
    """
    mask_norm = torch.from_numpy(mask)
    flattened = mask_norm.flatten().unique()
    sorted_values = torch.sort(flattened, descending=True).values
    threshold_value = sorted_values[num_superpixels]

    important_features = torch.where(mask_norm >= threshold_value, mask_norm, torch.zeros_like(mask_norm))
    important_features[important_features < 1e-8] = 0 # Essentially zero but floating point errors
    important_features[important_features >= 1e-8] = 1

    return important_features.squeeze(0).numpy()

def create_visible_mask(visible_attribution, threshold):
    """
    Creates a visible mask by thresholding the input attribution map.

    Parameters:
    - visible_attribution (numpy.ndarray): The input attribution map as a NumPy array.
    - threshold (float): The threshold value for determining visible features.

    Returns:
    - visible_mask (numpy.ndarray): The visible mask where features above the threshold are preserved (set to 1),
                                    and features below the threshold are removed (set to 0).
    """
    visible_mask = np.copy(visible_attribution)
    visible_mask[(visible_mask < threshold) & (visible_mask > 0)] = 0
    #visible_mask[(visible_mask > -0.1) & (visible_mask < 0)] = 0.0
    visible_mask[visible_mask != 0] = 1

    return visible_mask

############################################
################ Metrics ###################

def ncc(mask1, mask2, zero_norm=True):
    """
    Calculates the normalized cross-correlation (NCC) between two masks.

    Parameters:
    - mask1 (numpy.ndarray): The first input mask as a NumPy array.
    - mask2 (numpy.ndarray): The second input mask as a NumPy array.
    - zero_norm (bool): Flag indicating whether to perform zero normalization. If True, masks are zero-normalized before correlation calculation.

    Returns:
    - corr (float): The normalized cross-correlation value between the two masks.
    """

    #print(f"Mask1: {mask1}")
    #print(f"Mask2: {mask2}")

    a = mask1.flatten()
    v = mask2.flatten()

    std_a = np.std(a)
    std_v = np.std(v)

    if zero_norm:
        a_out = (a - np.mean(a)) / (std_a * len(a))
        v_out = (v - np.mean(v)) / std_v
    else:
        a_out = a / (std_a * len(a))
        v_out = v / std_v

    if std_a.item() == 0.0:
        a_out = np.zeros_like(a_out)
    if std_v.item() == 0.0 or np.isnan(std_v):
        v_out = np.zeros_like(v_out)

    #print(f"unique v values: {np.unique(v)}")
    #print(f"a_out: {a_out}")
    #print(f"v_out: {v_out}")
    #print(f"std_a: {std_a}")
    #print(f"mean_a: {np.mean(a)}")
    #print(f"mean_v: {np.mean(v)}")
    #print(f"v minus mean_v: {v - np.mean(v)}")
    #print(f"std_v: {std_v}")
    #print(f"Corr: {np.correlate(a_out, v_out)}")
    corr = np.correlate(a_out, v_out)
    
    return corr.item()

def cs(mask, confounder):
    """
    Calculates the confounder sensitivity (CS) by computing the ratio of the intersection of the mask and confounder to the total confounder area.

    Parameters:
    - mask (numpy.ndarray): The mask as a binary NumPy array.
    - confounder (numpy.ndarray): The confounder as a binary NumPy array.

    Returns:
    - cs_score (float): The confounder sensitivity, representing the ratio of the intersection of the mask and confounder to the total confounder area.
    """
    hitts = np.logical_and(mask, confounder)
    return np.sum(hitts) / np.sum(confounder)

def complexity(visible_attribution):
    """
    Calculates the complexity score of the visible attribution map by measuring its compression ratio.

    Parameters:
    - visible_attribution (numpy.ndarray): The visible attribution map as a NumPy array.

    Returns:
    - simplicity_score (float): The inverse of the complexity score, representing the inverse of the compression ratio.
    """
    # Convert the attribution map to a Torch tensor
    attribution_tensor = torch.from_numpy(visible_attribution)
    # Calculate the size of the tensor before compression
    tensor_size = attribution_tensor.element_size() * attribution_tensor.numel()
    # Convert the attribution tensor to a PIL Image
    image = transforms.functional.to_pil_image(attribution_tensor)
    # Create a BytesIO object
    output_buffer = io.BytesIO()
    # Compress the image and save it to the buffer
    image.save(output_buffer, format='PNG', optimize=True)
    # Get the size of the compressed image in bytes
    compressed_size = output_buffer.tell()
    # Close the buffer
    output_buffer.close()
    CR = tensor_size / compressed_size

    return 1 - (1 / CR)

def compactness(mask, confounder):
    """
    Calculates the compactness score of a mask by measuring the proportion of noise pixels to the total mask area.

    Parameters:
    - mask (numpy.ndarray): The mask as a binary NumPy array.
    - confounder (numpy.ndarray): The confounder as a binary NumPy array.

    Returns:
    - compactness_score (float): The compactness score, representing the proportion of noise pixels to the total mask area.
    """

    hitts = np.logical_and(mask, confounder) 
    noise = mask-hitts 
    return ( 1 - (np.sum(noise) / np.sum(mask)) )

def remove_important_pixels(img, mask, ratio):
    # Calculate the threshold value based on the 2% most important values of the mask
    num_pixels = mask.numel()
    num_pixels_ratiopercent = int(num_pixels * ratio)
    threshold, _ = torch.topk(mask.view(-1), num_pixels_ratiopercent, sorted=True)
    threshold = threshold[-1]
    

    # Set the corresponding pixels in the image to 0 based on the threshold
    mask_thresholded = torch.where(mask > threshold, torch.tensor(0.), torch.tensor(1.))
    img = img * mask_thresholded
    #num_zeros = img.numel() - img.nonzero().size(0)

    return img

def flip_ratio(spu_img, norm_img, model, mask, threshold, softmax, which_model):
    """
    Calculates the flip ratio by removing the pixels highlighted in the mask and evaluating the model's prediction on the modified image.

    Parameters:
    - spu_img (torch.Tensor): The spu input image as a Torch tensor.
    - norm_img (torch.Tensor): The normal input image as a Torch tensor.
    - model: The model used for prediction.
    - mask (torch.Tensor): The mask as a Torch tensor.

    Returns:
    - flip_ratio (float): The flip ratio, representing the model's prediction on the modified image with the removed pixels.
    """
    #print(torch.count_nonzero(mask))
    #plt.imshow(mask, cmap="gray")
    #plt.title("Mask")  
    #plt.show()
    flipped_mask = 1 - mask 
    #plt.imshow(flipped_mask, cmap="gray")
    #plt.title("Flipped Mask")
    #plt.show()
    image = (spu_img.squeeze(0) * flipped_mask).float()
    image2 = (norm_img.squeeze(0) * mask).float()
    #plt.imshow(image[0].squeeze(0), cmap="gray")
    #plt.title("Image")
    #plt.show()
    #plt.imshow(image2[0].squeeze(0), cmap="gray")
    #plt.title("Image2")
    #plt.show()
    #image = torch.where(image == 0, 1, image)
    image = image + image2
    #plt.imshow(image[0].squeeze(0), cmap="gray")
    #plt.title("Removal")
    #plt.show()
    #if which_model == "bcos-resnet":
    #    image = (original_image.squeeze(0) * flipped_mask).float()
    #    print(image.shape)
    #    image = extend_channels(image.unsqueeze(0))
    #    print(image.shape)
    # else:
    #    image = (original_image.squeeze(0) * flipped_mask).float()

    output = model(image.unsqueeze(0))

    if which_model == "cam":
        output = output["logits"]

    if softmax:
        if which_model == "calm":
            if output["probs"][:, 1] > threshold.item():
                prediction = 1
            else:
                prediction = 0
        else:
            #prediction = torch.max(torch.softmax(model(image.unsqueeze(0)), dim=1),dim=1).indices.item()
            if (torch.softmax(output, dim=1)[:, 1]).item() > threshold.item():
                prediction = 1
            else:
                prediction = 0
    else:
        if torch.sigmoid(output).item() > threshold.item():
            prediction = 1
        else:
            prediction = 0
    return prediction

############################################################
################ Plot Attributions/Masks ###################

def plot_attributions(axes, l, iterations, spu_img, spu_attr_norm, norm_img, norm_attr_norm, explainer_name):
    """
    Plots the attributions of the superpixel-uniform and normal methods on the given axes.

    Parameters:
    - axes (numpy.ndarray): The array of matplotlib axes for plotting.
    - l (int): The row index of the current iteration.
    - iterations (int): The column index of the current iteration.
    - spu_img (torch.Tensor): The input image for the superpixel-uniform method as a Torch tensor.
    - spu_attr_norm (numpy.ndarray): The normalized attributions of the superpixel-uniform method as a NumPy array.
    - norm_img (torch.Tensor): The input image for the normal method as a Torch tensor.
    - norm_attr_norm (numpy.ndarray): The normalized attributions of the normal method as a NumPy array.
    - explainer_name (str): The name of the explainer method.

    Returns:
    - None
    """
    plt.style.use('seaborn-white')
    csfont = {'fontname':'Comic Sans MS'}


    axes[l+1][iterations].imshow(spu_img.cpu().squeeze(0).squeeze(0), alpha=1, cmap="gray")
    axes[l+1][iterations].imshow(spu_attr_norm, 
            vmin=-1, vmax=1, 
            cmap=LinearSegmentedColormap.from_list("redwhiteblue", ["#ef8a62", "#f7f7f7", "#67a9cf"]),
            alpha=0.8
            )
    axes[l+1][iterations].set_xticks([])
    axes[l+1][iterations].set_yticks([])

    axes[l+1][iterations+3].imshow(norm_img.squeeze(0).squeeze(0).cpu(), alpha=1, cmap="gray")
    axes[l+1][iterations+3].imshow(norm_attr_norm, 
            vmin=-1, vmax=1, 
            cmap=LinearSegmentedColormap.from_list("redwhiteblue", ["#ef8a62", "#f7f7f7", "#67a9cf"]), 
            alpha=0.8)
    axes[l+1][iterations+3].set_xticks([])
    axes[l+1][iterations+3].set_yticks([])

    if l == 0:
        axes[0][iterations].imshow(spu_img.cpu().squeeze(0).squeeze(0), cmap="gray")
        axes[0][iterations].set_xticks([])
        axes[0][iterations].set_yticks([])

        axes[0][iterations+3].imshow(norm_img.cpu().squeeze(0).squeeze(0), cmap="gray")
        axes[0][iterations+3].set_xticks([])
        axes[0][iterations+3].set_yticks([])

    if iterations == 0:
        axes[l+1][0].set_ylabel(explainer_name, fontsize=8, **csfont)

def plot_masks(axes, l, iterations, spu_img, sparse_mask, visible_mask, explainer_name):
    """
    Plots the sparse mask and visible mask on the given axes.

    Parameters:
    - axes (numpy.ndarray): The array of matplotlib axes for plotting.
    - l (int): The row index of the current iteration.
    - iterations (int): The column index of the current iteration.
    - spu_img (torch.Tensor): The input image for the superpixel-uniform method as a Torch tensor.
    - sparse_mask (numpy.ndarray): The sparse mask as a NumPy array.
    - visible_mask (numpy.ndarray): The visible mask as a NumPy array.
    - explainer_name (str): The name of the explainer method.

    Returns:
    - None
    """
    plt.style.use('seaborn-white')
    csfont = {'fontname':'Comic Sans MS'}

    axes[l+1][iterations].imshow(sparse_mask)
    axes[l+1][iterations].set_xticks([])
    axes[l+1][iterations].set_yticks([])

    axes[l+1][iterations+3].imshow(visible_mask)
    axes[l+1][iterations+3].set_xticks([])
    axes[l+1][iterations+3].set_yticks([])

    if l == 0:
        axes[0][iterations].imshow(spu_img.cpu().squeeze(0).squeeze(0), cmap="gray")
        axes[0][iterations].set_xticks([])
        axes[0][iterations].set_yticks([])

        axes[0][iterations+3].imshow(spu_img.cpu().squeeze(0).squeeze(0), cmap="gray")
        axes[0][iterations+3].set_xticks([])
        axes[0][iterations+3].set_yticks([])

    if iterations == 0:
        axes[l+1][0].set_ylabel(explainer_name, fontsize=8, **csfont)