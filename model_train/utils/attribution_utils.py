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

###############################################
############# Confounder ######################

def create_tag(path):
    white_board = Image.fromarray(np.ones((320, 320))*255)
    I1 = ImageDraw.Draw(white_board)
    myFont = ImageFont.truetype(path, 18)
    I1.text((20, 280), "CXR-ROOM1", font=myFont, fill=(0))
    # white_board.show()
    mask = np.array(white_board)
    mask = 1 - mask/255
    return mask

def create_expanded_confounder(confounder):
    expanded_mask = gaussian_filter(confounder, 5.0)
    expanded_mask[expanded_mask < 0.1] = 0
    expanded_mask[expanded_mask != 0] = 1
    return expanded_mask

def create_grid():
    image_width = 320
    image_height = 320
    grid_size = 16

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

def get_attribution(explainer, random_explainer, spu_img, norm_img):
    spu_attr = explainer.get_attributions(spu_img, 0)
    norm_attr = explainer.get_attributions(norm_img, 0)
    spu_attr_random = random_explainer.get_attributions(spu_img, 0)

    return spu_attr, norm_attr, spu_attr_random

def get_attribution_DTD(explainer, spu_img, norm_img, act_store_model, act_store_model_random):
    module_stack, output = act_store_model(spu_img)
    spu_attr = explainer(module_stack, output, 1, "resnet").squeeze(0).numpy()
    module_stack, output = act_store_model(norm_img)
    norm_attr = explainer(module_stack, output, 1, "resnet").squeeze(0).numpy()
    module_stack, output = act_store_model_random(spu_img)
    spu_attr_random = explainer(module_stack, output, 1, "resnet").squeeze(0).numpy() 

    return spu_attr, norm_attr, spu_attr_random

###########################################
################ Visual ###################

def create_visual(visual, clip=None, smooth=None):
    if smooth is not None:
        visual = gaussian_filter(visual, 5.0)
    if clip is not None:
        visual = visual / np.percentile(visual, 99.0)
    else:
        visual = visual / np.max(visual)
    return np.clip(visual, 0, clip)

##########################################
################ Masks ###################

def create_sparse_mask(mask, ratio):
    mask_norm = torch.from_numpy(mask)

    # Sort the values in descending order
    flattened = mask_norm.flatten()
    sorted_indices = torch.argsort(flattened, descending=True)

    # Compute the threshold value
    cutoff = int(len(sorted_indices) * ratio)
    threshold_value = flattened[sorted_indices[cutoff]]

    important_features = torch.where(mask_norm >= threshold_value, mask_norm, torch.zeros_like(mask_norm))
    important_features[important_features < 1e-7] = 0 # Essentially zero but floating point errors
    important_features[important_features >= 1e-7] = 1

    return important_features.squeeze(0).numpy()

def create_calibrated_sparse_mask(mask, num_superpixels):
    mask_norm = torch.from_numpy(mask)
    flattened = mask_norm.flatten().unique()
    sorted_values = torch.sort(flattened, descending=True).values
    threshold_value = sorted_values[num_superpixels]

    important_features = torch.where(mask_norm >= threshold_value, mask_norm, torch.zeros_like(mask_norm))
    important_features[important_features < 1e-7] = 0 # Essentially zero but floating point errors
    important_features[important_features >= 1e-7] = 1

    return important_features.squeeze(0).numpy()

def create_visible_mask(visible_attribution, threshold):
    visible_mask = np.copy(visible_attribution)
    visible_mask[(visible_mask < threshold) & (visible_mask > 0)] = 0
    #visible_mask[(visible_mask > -0.1) & (visible_mask < 0)] = 0.0
    visible_mask[visible_mask != 0] = 1

    return visible_mask

############################################
################ Metrics ###################

def ncc(mask1, mask2, zero_norm=True):
    a = mask1.flatten()
    v = mask2.flatten()

    if zero_norm:
        a_out = (a - np.mean(a)) / (np.std(a) * len(a))
        v_out = (v - np.mean(v)) / np.std(v)
    else:
        a_out = a / (np.std(a) * len(a))
        v_out = v / np.std(v)

    if np.std(a).item() == 0.0:
        a_out = np.zeros_like(a_out)
    if np.std(v).item() == 0.0:
        v_out = np.zeros_like(v_out)

    corr = np.correlate(a_out, v_out)
    
    return corr.item()

def cs(mask, confounder):
    hitts = np.logical_and(mask, confounder)
    return np.sum(hitts) / np.sum(confounder)

def complexity(visible_attribution):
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
    hitts = np.logical_and(mask, confounder) 
    noise = mask-hitts 
    return ( 1 - (np.sum(noise) / np.sum(mask)) )

def flip_ratio(original_image, model, mask):
    flipped_mask = 1 - mask 
    image = (original_image.squeeze(0) * flipped_mask).float()
    return torch.sigmoid(model(image.unsqueeze(0))).round().item()

############################################################
################ Plot Attributions/Masks ###################

def plot_attributions(axes, l, iterations, spu_img, spu_attr_norm, norm_img, norm_attr_norm, explainer_name):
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