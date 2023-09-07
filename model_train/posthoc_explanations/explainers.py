# Import Captum Explainers
from captum.attr import Saliency, GuidedBackprop, IntegratedGradients, LRP, InputXGradient
from captum.attr import GuidedGradCam, LayerGradCam
from captum.attr import LayerAttribution, NoiseTunnel
from captum.attr import Lime, DeepLiftShap, ShapleyValueSampling, Occlusion, DeepLift

from posthoc_explanations.gradcam import GradCAM, GradCAMpp
from posthoc_explanations.rise import RISE

import torchvision.models as models

# Segmentation Algos
from skimage.segmentation import slic, quickshift, felzenszwalb, watershed, morphological_chan_vese, inverse_gaussian_gradient

# Utils for Perturbation Methods
from skimage.color import gray2rgb
import skimage

# For Gift Explainer
import torchxrayvision as xrv

# Standard Imports
import torch
from torchvision import transforms
import numpy as np
from torch.nn import functional as F

# Import own modules
from utils.train_utils import to_numpy

import os 

import PIL

#####################   EXPLAINERS (GRADIENT METHODS)   ##########################
###################################################################################

class InputGradient_explainer():
    """
    Input Gradient Post-Hoc Method
    """
    def __init__(self, model, noise=False, nt_samples=50, nt_type="smoothgrad"):
        """
        Initialize the InputGradient_explainer.

        Parameters:
        - model (torch.nn.Module): The model for which attributions are computed.
        - noise (bool): Whether to apply noise tunneling for smooth gradients. Default is False.
        - nt_samples (int): The number of noise samples used for smooth gradients. Default is 50.
        - nt_type (str): The type of noise for smooth gradients ("smoothgrad" or "vargrad"). Default is "smoothgrad".
        """
        self.explainer = Saliency(model)
        self.name = "Input Gradient"
        self.noise = noise
        self.nt_samples = nt_samples
        self.nt_type = nt_type

        if self.noise:
            self.explainer = NoiseTunnel(self.explainer)
            self.name = "SmoothGrad"

    def get_attributions(self, input, target_label_idx):
        """
        Compute the attributions for the given input tensor and target label index.

        Parameters:
        - input (torch.Tensor): The input tensor for which to compute attributions.
        - target_label_idx (int): The index of the target label.

        Returns:
        - attributions (numpy.ndarray): The computed attributions as a NumPy array.
        """
        input = torch.autograd.Variable(input, requires_grad=True)
        if self.noise:
            attributions = self.explainer.attribute(input, target=target_label_idx, abs=False, nt_type=self.nt_type, nt_samples=self.nt_samples, stdevs=input.std().item())
        else:
            attributions = self.explainer.attribute(input, target=target_label_idx, abs=False)

        return to_numpy(attributions).squeeze(0)

###############################################################
###############################################################

class IntegratedGradient_explainer():
    """
    Integrated Gradient Post-Hoc Method
    """
    def __init__(self, model, noise=False, nt_samples=5, nt_type="smoothgrad"):
        """
        Initialize the IntegratedGradient_explainer.

        Parameters:
        - model (torch.nn.Module): The model for which attributions are computed.
        - noise (bool): Whether to apply noise tunneling for smooth gradients. Default is False.
        - nt_samples (int): The number of noise samples used for smooth gradients. Default is 5.
        - nt_type (str): The type of noise for smooth gradients ("smoothgrad" or "vargrad"). Default is "smoothgrad".
        """
        self.explainer = IntegratedGradients(model, multiply_by_inputs=True)
        self.name = "Integrated Gradient"
        self.noise = noise
        self.nt_samples = nt_samples
        self.nt_type = nt_type

        if self.noise:
            self.explainer = NoiseTunnel(self.explainer)
            self.name = self.name + " ("+self.nt_type +"-"+ str(self.nt_samples)+")"

    def get_attributions(self, input, target_label_idx):
        """
        Compute the attributions for the given input tensor and target label index.

        Parameters:
        - input (torch.Tensor): The input tensor for which to compute attributions.
        - target_label_idx (int): The index of the target label.

        Returns:
        - attributions (numpy.ndarray): The computed attributions as a NumPy array.
        """
        input = torch.autograd.Variable(input, requires_grad=True)
        if self.noise:
            attributions = self.explainer.attribute(input, target=target_label_idx, nt_type=self.nt_type, nt_samples=self.nt_samples)
        else:
            attributions = self.explainer.attribute(input, target=target_label_idx, n_steps=20)

        return to_numpy(attributions).squeeze(0)

###############################################################
###############################################################
    
class DeepLiftShap_explainer():
    """
    DeepLift Shapley Values Post-Hoc Method
    """
    def __init__(self, model):
        """
        Initialize the DeepLiftShap_explainer.

        Parameters:
        - model (torch.nn.Module): The model for which attributions are computed.
        """
        self.explainer = DeepLiftShap(model)
        self.name = "DeepLiftShap"

    def get_attributions(self, input, target_label_idx):
        """
        Compute the attributions for the given input tensor and target label index.

        Parameters:
        - input (torch.Tensor): The input tensor for which to compute attributions.
        - target_label_idx (int): The index of the target label.

        Returns:
        - attributions (numpy.ndarray): The computed attributions as a NumPy array.
        """
        input = torch.autograd.Variable(input, requires_grad=True)
        attributions_lgc = self.explainer.attribute(input, target=target_label_idx, baselines=torch.zeros_like(input))

        return to_numpy(attributions_lgc).squeeze(0)
    
class DeepLift_explainer():
    """
    DeepLift Post-Hoc Method
    """
    def __init__(self, model):
        """
        Initialize the DeepLift_explainer.

        Parameters:
        - model (torch.nn.Module): The model for which attributions are computed.
        """
        self.explainer = DeepLift(model)
        self.name = "DeepLift"

    def get_attributions(self, input, target_label_idx):
        """
        Compute the attributions for the given input tensor and target label index.

        Parameters:
        - input (torch.Tensor): The input tensor for which to compute attributions.
        - target_label_idx (int): The index of the target label.

        Returns:
        - attributions (numpy.ndarray): The computed attributions as a NumPy array.
        """
        input = torch.autograd.Variable(input, requires_grad=True)
        attributions_lgc = self.explainer.attribute(input, target=target_label_idx)

        return to_numpy(attributions_lgc).squeeze(0)

###############################################################
###############################################################

class GuidedBackprop_explainer():
    """
    Guided Backpropagation Post-Hoc Method
    """
    def __init__(self, model, noise=False, nt_samples=50, nt_type="smoothgrad"):
        """
        Initialize the GuidedBackprop_explainer.

        Parameters:
        - model (torch.nn.Module): The model for which attributions are computed.
        - noise (bool): Whether to apply noise tunneling. Default is False.
        - nt_samples (int): The number of noise samples used. Default is 50.
        - nt_type (str): The type of noise. Default is "smoothgrad".
        """
        self.explainer = GuidedBackprop(model)
        self.name = "Guided Backprop"
        self.noise = noise
        self.nt_samples = nt_samples
        self.nt_type = nt_type

        if self.noise:
            self.explainer = NoiseTunnel(self.explainer)
            self.name = self.name + " ("+ self.nt_type +"-"+ str(self.nt_samples)+")"

    def get_attributions(self, input, target_label_idx):
        """
        Compute the attributions for the given input tensor and target label index.

        Parameters:
        - input (torch.Tensor): The input tensor for which to compute attributions.
        - target_label_idx (int): The index of the target label.

        Returns:
        - attributions (numpy.ndarray): The computed attributions as a NumPy array.
        """
        input = torch.autograd.Variable(input, requires_grad=True)
        if self.noise:
            attributions_lgc = self.explainer.attribute(input, target=target_label_idx, nt_type=self.nt_type, nt_samples=self.nt_samples)
        else:
            attributions_lgc = self.explainer.attribute(input, target=target_label_idx)

        return to_numpy(attributions_lgc).squeeze(0)

###############################################################
###############################################################

class LRP_explainer():
    """
    Layer-wise Relevance Propagation (LRP) Post-Hoc Method
    """
    def __init__(self, model, noise=False, nt_samples=50, nt_type="smoothgrad"):
        """
        Initialize the LRP_explainer.

        Parameters:
        - model (torch.nn.Module): The model for which attributions are computed.
        - noise (bool): Whether to apply noise tunneling. Default is False.
        - nt_samples (int): The number of noise samples used. Default is 50.
        - nt_type (str): The type of noise. Default is "smoothgrad".
        """
        self.explainer = LRP(model)
        self.name = "LRP"
        self.noise = noise
        self.nt_samples = nt_samples
        self.nt_type = nt_type

        if self.noise:
            self.explainer = NoiseTunnel(self.explainer)
            self.name = self.name + " ("+self.nt_type +"-"+ str(self.nt_samples)+")"

    def get_attributions(self, input, target_label_idx):
        """
        Compute the attributions for the given input tensor and target label index.

        Parameters:
        - input (torch.Tensor): The input tensor for which to compute attributions.
        - target_label_idx (int): The index of the target label.

        Returns:
        - attributions (numpy.ndarray): The computed attributions as a NumPy array.
        """
        if self.noise:
            attributions_lgc = self.explainer.attribute(input, target=target_label_idx, nt_type=self.nt_type, nt_samples=self.nt_samples)
        else:
            attributions_lgc = self.explainer.attribute(input, target=target_label_idx)

        return to_numpy(attributions_lgc).squeeze(0)
    
############################################################################################################
############################################################################################################

class InputXGradient_explainer():
    """
    Input times Gradient Post-Hoc Method
    """
    def __init__(self, model, noise=False, nt_samples=50, nt_type="smoothgrad"):
        """
        Initialize the InputXGradient_explainer.

        Parameters:
        - model (torch.nn.Module): The model for which attributions are computed.
        - noise (bool): Whether to apply noise tunneling. Default is False.
        - nt_samples (int): The number of noise samples used. Default is 50.
        - nt_type (str): The type of noise. Default is "smoothgrad".
        """
        self.explainer = InputXGradient(model)
        self.name = "Input X Gradient"
        self.noise = noise
        self.nt_samples = nt_samples
        self.nt_type = nt_type

        if self.noise:
            self.explainer = NoiseTunnel(self.explainer)
            self.name = self.name + " ("+self.nt_type +"-"+ str(self.nt_samples)+")"

    def get_attributions(self, input, target_label_idx):
        """
        Compute the attributions for the given input tensor and target label index.

        Parameters:
        - input (torch.Tensor): The input tensor for which to compute attributions.
        - target_label_idx (int): The index of the target label.

        Returns:
        - attributions (numpy.ndarray): The computed attributions as a NumPy array.
        """
        input = torch.autograd.Variable(input, requires_grad=True)
        if self.noise:
            attributions = self.explainer.attribute(input, target=target_label_idx, nt_type=self.nt_type, nt_samples=self.nt_samples)
        else:
            attributions = self.explainer.attribute(input, target=target_label_idx)

        return to_numpy(attributions).squeeze(0)

#####################   EXPLAINERS - (CAM-BASED)   #############################################
####################################################################################################

class GCam_explainer():
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM) Post-Hoc Method
    """
    def __init__(self, model, layer):
        """
        Initialize the GCam_explainer.

        Parameters:
        - model (torch.nn.Module): The model for which attributions are computed.
        - layer (str): The target layer name or identifier.
        """
        self.explainer = LayerGradCam(model, layer)
        self.name = "GradCam"

    def get_attributions(self, input, target_label_idx):
        """
        Compute the attributions for the given input tensor and target label index.

        Parameters:
        - input (torch.Tensor): The input tensor for which to compute attributions.
        - target_label_idx (int): The index of the target label.

        Returns:
        - attributions (numpy.ndarray): The computed attributions as a NumPy array.
        """
        input = torch.autograd.Variable(input, requires_grad=True)
        attributions_lgc = self.explainer.attribute(input, target=target_label_idx)
        #print(attributions_lgc.shape)
        upsamp_attr_lgc = LayerAttribution.interpolate(attributions_lgc, input.shape[2:], interpolate_mode="nearest")

        return to_numpy(upsamp_attr_lgc).squeeze(0)

###############################################################
###############################################################

class GradCampp_explainer():
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM++) Post-Hoc Method
    """
    def __init__(self, model, layer):
        """
        Initialize the CAM_explainer.
        """
        self.model = model
        self.layer = layer
        self.name = "GradCam++"


    def get_attributions(self, input, target_label_idx):
        """
        Compute the attributions for the given input tensor and target label index.

        Parameters:
        - model (torch.nn.Module): The model for which attributions are computed.
        - input (torch.Tensor): The input tensor for which to compute attributions.
        - target_label_idx (int): The index of the target label.

        Returns:
        - attributions (numpy.ndarray): The computed attributions as a NumPy array.
        """
        resnet_model_dict = dict(type='resnet', arch=self.model, layer_name=self.layer, input_size=(320, 320))
        resnet_gradcampp = GradCAMpp(resnet_model_dict, True)

        upsamp_attr_lgc, _ = resnet_gradcampp(input)

        print(upsamp_attr_lgc)

        return to_numpy(upsamp_attr_lgc).squeeze(0)
    
class GuidedGCampp_explainer():
    """
    Guided Gradient-weighted Class Activation Mapping (Guided Grad-CAM++) Post-Hoc Method
    """
    def __init__(self, model, layer):
        """
        Initialize the CAM_explainer.
        """
        self.model = model
        self.explainer = GuidedBackprop(model)
        self.layer = layer
        self.name = "Guided GradCam++"


    def get_attributions(self, input, target_label_idx):
        """
        Compute the attributions for the given input tensor and target label index.

        Parameters:
        - model (torch.nn.Module): The model for which attributions are computed.
        - input (torch.Tensor): The input tensor for which to compute attributions.
        - target_label_idx (int): The index of the target label.

        Returns:
        - attributions (numpy.ndarray): The computed attributions as a NumPy array.
        """
        resnet_model_dict = dict(type='resnet', arch=self.model, layer_name=self.layer, input_size=(320, 320))
        resnet_gradcampp = GradCAMpp(resnet_model_dict, True)
        upsamp_attr_lgc, _ = resnet_gradcampp(input)

        attributions_lgc = self.explainer.attribute(input, target=target_label_idx)

        upsamp_attr_lgc = torch.mul(attributions_lgc, upsamp_attr_lgc)

        return to_numpy(upsamp_attr_lgc).squeeze(0)
    
###############################################################
###############################################################

class GuidedGCam_explainer():
    """
    Guided Gradient-weighted Class Activation Mapping (Guided Grad-CAM) Post-Hoc Method
    """
    def __init__(self, model, layer):
        """
        Initialize the GCam_explainer.

        Parameters:
        - model (torch.nn.Module): The model for which attributions are computed.
        - layer (str): The target layer name or identifier.
        """
        self.explainer = GuidedGradCam(model, layer)
        self.name = "Guided GradCam"

    def get_attributions(self, input, target_label_idx):
        """
        Compute the attributions for the given input tensor and target label index.

        Parameters:
        - input (torch.Tensor): The input tensor for which to compute attributions.
        - target_label_idx (int): The index of the target label.

        Returns:
        - attributions (numpy.ndarray): The computed attributions as a NumPy array.
        """
        input = torch.autograd.Variable(input, requires_grad=True)
        attributions_lgc = self.explainer.attribute(input, target=target_label_idx, interpolate_mode="nearest")

        return to_numpy(attributions_lgc).squeeze(0)

#####################   EXPLAINERS - (PERTURBATION-BASED)   ##########################
####################################################################################################

class ShapleyValues_explainer():
    """
    Shapley Values Sampling Post-Hoc Method
    """
    def __init__(self, model, mask, own_mask=None, device=None):
        """
        Initialize the ShapleyValues_explainer.

        Parameters:
        - model (torch.nn.Module): The model for which attributions are computed.
        - mask (str): The type of mask to use for Shapley values computation ("slic", "quickshift", "felzenszwalb",
                      "watershed", "morphological_chan_vese", "inverse_gaussian_gradient", or "own").
        - own_mask (numpy.ndarray): Optional. Custom mask to use when `mask` is set to "own". Default is None.
        - device (torch.device): Optional. The device to use for computations. If None, defaults to CPU. Default is None.
        """
        self.explainer = ShapleyValueSampling(model)
        self.name = "Shap"
        self.mask = mask
        self.own_mask = own_mask
        if device is not None:
            self.device = device
        else: 
            self.device = torch.device("cpu")

    def get_attributions(self, input, target_label_idx):
        """
        Compute the attributions for the given input tensor and target label index.

        Parameters:
        - input (torch.Tensor): The input tensor for which to compute attributions.
        - target_label_idx (int): The index of the target label.

        Returns:
        - attributions (numpy.ndarray): The computed attributions as a NumPy array.
        """
        if self.mask == "slic":
            img = np.transpose(input.squeeze(0).cpu().numpy(), (1,2,0))
            mask =  slic(img, max_num_iter=200, sigma=input.std().item(), n_segments=20, compactness=0.1) #n_segments=20, compactness=10
        elif self.mask == "quickshift":
            img = input.squeeze(0).squeeze(0).cpu().numpy()
            img = gray2rgb(img)
            mask =  quickshift(img) 
        elif self.mask == "felzenszwalb":
            img = np.transpose(input.squeeze(0).cpu().numpy(), (1,2,0))
            mask =  felzenszwalb(img)
        elif self.mask == "watershed":
            img = np.transpose(input.squeeze(0).cpu().numpy(), (1,2,0))
            mask =  watershed(img).squeeze(2)
        elif self.mask == "morphological_chan_vese":
            img = np.transpose(input.squeeze(0).cpu().numpy(), (1,2,0)).squeeze(2)
            mask = morphological_chan_vese(img, num_iter=100)
            mask = np.int64(mask)
        elif self.mask == "inverse_gaussian_gradient":
            img = np.transpose(input.squeeze(0).cpu().numpy(), (1,2,0)).squeeze(2)
            mask = inverse_gaussian_gradient(img, alpha=0.5, sigma=2)
            mask = np.int64(mask*255)
        elif self.mask == "own": 
            mask = self.own_mask.astype(int)
        else: 
            raise NotImplementedError
    
        attributions = self.explainer.attribute(input, target=target_label_idx, feature_mask=torch.from_numpy(mask).to(self.device), show_progress=False) #n_samples=10
        return to_numpy(attributions).squeeze(0)

###############################################################
###############################################################

class Lime_explainer():
    """
    Lime Post-Hoc Method
    """
    def __init__(self, model, mask, own_mask=None, device=None):
        """
        Initialize the Lime_explainer.

        Parameters:
        - model (torch.nn.Module): The model for which attributions are computed.
        - mask (str): The type of mask to use for Lime computation ("slic", "quickshift", "felzenszwalb",
                      "watershed", "morphological_chan_vese", "inverse_gaussian_gradient", or "own").
        - own_mask (numpy.ndarray): Optional. Custom mask to use when `mask` is set to "own". Default is None.
        - device (torch.device): Optional. The device to use for computations. If None, defaults to CPU. Default is None.
        """
        self.explainer = Lime(model)
        self.name = "Lime"
        self.mask = mask
        self.own_mask = own_mask
        if device is not None:
            self.device = device
        else: 
            self.device = torch.device("cpu")

    def get_attributions(self, input, target_label_idx):
        """
        Compute the attributions for the given input tensor and target label index.

        Parameters:
        - input (torch.Tensor): The input tensor for which to compute attributions.
        - target_label_idx (int): The index of the target label.

        Returns:
        - attributions (numpy.ndarray): The computed attributions as a NumPy array.
        """
        if self.mask == "slic":
            img = np.transpose(input.squeeze(0).cpu().numpy(), (1,2,0))
            mask =  slic(img, max_num_iter=200, sigma=input.std().item(), n_segments=20, compactness=0.1) #n_segments=20, compactness=10
        elif self.mask == "quickshift":
            img = input.squeeze(0).squeeze(0).cpu().numpy()
            img = gray2rgb(img)
            mask =  quickshift(img) 
        elif self.mask == "felzenszwalb":
            img = np.transpose(input.squeeze(0).cpu().numpy(), (1,2,0))
            mask =  felzenszwalb(img)
        elif self.mask == "watershed":
            img = np.transpose(input.squeeze(0).cpu().numpy(), (1,2,0))
            mask =  watershed(img).squeeze(2)
        elif self.mask == "morphological_chan_vese":
            img = np.transpose(input.squeeze(0).cpu().numpy(), (1,2,0)).squeeze(2)
            mask = morphological_chan_vese(img, num_iter=100)
            mask = np.int64(mask)
        elif self.mask == "inverse_gaussian_gradient":
            img = np.transpose(input.squeeze(0).cpu().numpy(), (1,2,0)).squeeze(2)
            mask = inverse_gaussian_gradient(img, alpha=0.5, sigma=2)
            mask = np.int64(mask*255)
        elif self.mask == "own": 
            mask = self.own_mask.astype(int)
        else: 
            raise NotImplementedError

        attributions = self.explainer.attribute(input, target=target_label_idx, feature_mask=torch.from_numpy(mask).to(self.device), show_progress=False, n_samples=500)
        return to_numpy(attributions).squeeze(0)
    
###############################################################
###############################################################

class Occlusion_explainer():
    """
    Occlusion Post-Hoc Method
    """
    def __init__(self, model, device=None):
        """
        Initialize the Occlusion_explainer.

        Parameters:
        - model (torch.nn.Module): The model for which attributions are computed.
        - device (torch.device): Optional. The device to use for computations. If None, defaults to CPU. Default is None.
        """
        self.explainer = Occlusion(model)
        self.name = "Occlusion"
        if device is not None:
            self.device = device
        else: 
            self.device = torch.device("cpu")

    def get_attributions(self, input, target_label_idx):
        """
        Compute the attributions for the given input tensor and target label index.

        Parameters:
        - input (torch.Tensor): The input tensor for which to compute attributions.
        - target_label_idx (int): The index of the target label.

        Returns:
        - attributions (numpy.ndarray): The computed attributions as a NumPy array.
        """
        attributions = self.explainer.attribute(input, target=target_label_idx, sliding_window_shapes=(1,20,20), strides=20, show_progress=False)
        return to_numpy(attributions).squeeze(0)
    
###############################################################
###############################################################

class Rise_explainer():
    """
    RISE Post-Hoc Method
    """
    def __init__(self, model, device=None):
        """
        Initialize the Rise_explainer.

        Parameters:
        - model (torch.nn.Module): The model for which attributions are computed.
        - device (torch.device): Optional. The device to use for computations. If None, defaults to CPU. Default is None.
        """
        if device is not None:
            self.device = device
        else: 
            self.device = torch.device("cpu")

        self.explainer = RISE(model, (320,320), self.device, 250)
        self.name = "RISE"

        #maskspath = "posthoc_explanations/masks.npy"
        maskspath = '/mnt/qb/work/baumgartner/bkc446/datasets/masks.npy'
        self.explainer.generate_masks(N=150, s=8, p1=0.5, savepath=maskspath)


    def get_attributions(self, input, target_label_idx):
        """
        Compute the attributions for the given input tensor and target label index.

        Parameters:
        - input (torch.Tensor): The input tensor for which to compute attributions.
        - target_label_idx (int): The index of the target label.

        Returns:
        - attributions (numpy.ndarray): The computed attributions as a NumPy array.
        """
        attributions = self.explainer(input)

        print(attributions.shape)

        print( np.unique(np.clip(to_numpy(attributions), 0, None)) )

        #print(f"SHAPE: {attributions.shape}")
        return to_numpy(attributions)#.squeeze(0)
    

#####################   EXPLAINERS (Counterfactual)   ############################################### 
#####################################################################################################

# Adapt from https://github.com/mlmed/gifsplanation/blob/main/gif-attributionmaps.ipynb

class gif_explainer():
    """
    GIFexplainer (ResNetAE) Post-Hoc Method
    """
    def __init__(self, model):
        """
        Initialize the gif_explainer.

        Parameters:
        - model (torch.nn.Module): The model for which attributions are computed.
        """
        self.ae = xrv.autoencoders.ResNetAE(weights="101-elastic") #.cuda()
        self.model = model
        self.name = "GIFexplainer (ResNetAE)"

    def get_attributions(self, input, target_label_idx, positive_only=False):
        """
        Compute the attributions for the given input tensor and target label index.

        Parameters:
        - input (torch.Tensor): The input tensor for which to compute attributions.
        - target_label_idx (int): The index of the target label.
        - positive_only (bool): Optional. Whether to keep only positive attributions. Default is False.

        Returns:
        - attributions (numpy.ndarray): The computed attributions as a NumPy array.
        """
        input = transforms.Resize((224, 224))(input)
        attr = self.compute_attribution(input, self.model, target_label_idx, ae=self.ae)
        return attr

    def thresholdf(self, x, percentile):
        """
        Apply thresholding to the input tensor based on the given percentile.

        Parameters:
        - x (numpy.ndarray): The input tensor.
        - percentile (float): The percentile value for thresholding.

        Returns:
        - x_thresholded (numpy.ndarray): The thresholded tensor.
        """
        return x * (x > np.percentile(x, percentile))

    def compute_attribution(self, image, model, target_label_idx, ret_params=False, fixrange=None, p=0.0, ae=None,
                            sigma=0, threshold=False):
        """
        Compute the attributions using the GIFexplainer (ResNetAE) method.

        Parameters:
        - image (torch.Tensor): The input image tensor.
        - model (torch.nn.Module): The model for which to compute attributions.
        - target_label_idx (int): The index of the target label.
        - ret_params (bool): Optional. Whether to return additional parameters. Default is False.
        - fixrange (tuple): Optional. Fixed range for computing attributions. Default is None.
        - p (float): Optional. Interpolation parameter for computing attributions. Default is 0.0.
        - ae (torch.nn.Module): Optional. Autoencoder model. Default is None.
        - sigma (float): Optional. Sigma value for Gaussian filtering. Default is 0.
        - threshold (bool or float): Optional. Thresholding value or boolean flag for thresholding. Default is False.

        Returns:
        - attributions (numpy.ndarray): The computed attributions as a NumPy array.
        """
        image = image.clone().detach()
        image_shape = image.shape[-2:]
        image = image * 1024

        def clean(saliency):
            """
            Clean the saliency map by applying preprocessing steps.

            Parameters:
            - saliency (numpy.ndarray): The saliency map.

            Returns:
            - cleaned_saliency (numpy.ndarray): The cleaned saliency map.
            """
            saliency = np.abs(saliency)
            if sigma > 0:
                saliency = skimage.filters.gaussian(saliency,
                                                    mode='constant',
                                                    sigma=(sigma, sigma),
                                                    truncate=3.5)
            if threshold != False:
                saliency = self.thresholdf(saliency, 95 if threshold == True else threshold)
            return saliency

        method = "latentshift-max"
        if "latentshift" in method:

            z = ae.encode(image).detach()
            z.requires_grad = True
            xp = ae.decode(z, image_shape)
            # pred = F.sigmoid(model((image * p + xp * (1 - p))))[:, model.pathologies.index(target)]
            pred = F.sigmoid(model((image * p + xp * (1 - p))))[:, target_label_idx]
            dzdxp = torch.autograd.grad((pred), z)[0]

            cache = {}

            def compute_shift(lam):
                """
                Compute the shift for a given lambda value.

                Parameters:
                - lam (float): Lambda value.

                Returns:
                - xpp (torch.Tensor): Shifted image.
                - pred1 (numpy.ndarray): Predictions for the shifted image.
                """
                # print(lam)
                if lam not in cache:
                    xpp = ae.decode(z + dzdxp * lam, image_shape).detach()
                    # pred1 = F.sigmoid(model((image * p + xpp * (1 - p))))[:,
                    #         model.pathologies.index(target)].detach().cpu().numpy()
                    pred1 = F.sigmoid(model((image * p + xpp * (1 - p))))[:,
                            target_label_idx].detach().cpu().numpy()

                    cache[lam] = xpp, pred1
                return cache[lam]

            # determine range
            _, initial_pred = compute_shift(0)

            if fixrange:
                lbound, rbound = fixrange
            else:
                # search params
                step = 10
                # left range
                lbound = 0
                last_pred = initial_pred
                while True:
                    xpp, cur_pred = compute_shift(lbound)
                    # print("lbound",lbound, "last_pred",last_pred, "cur_pred",cur_pred)
                    if last_pred < cur_pred:
                        break
                    if initial_pred - 0.15 > cur_pred:
                        break
                    if lbound <= -1000:
                        break
                    last_pred = cur_pred
                    if np.abs(lbound) < step:
                        lbound = lbound - 1
                    else:
                        lbound = lbound - step

                # right range
                rbound = 0

            print(initial_pred, lbound, rbound)
            # lambdas = np.arange(lbound,rbound,(rbound+np.abs(lbound))//10)
            lambdas = np.arange(lbound, rbound, np.abs((lbound - rbound) / 10))
            ###########################

            y = []
            dimgs = []
            xp = ae.decode(z, image_shape)[0][0].unsqueeze(0).unsqueeze(0).detach()

            for lam in lambdas:
                xpp, pred = compute_shift(lam)
                dimgs.append(xpp.cpu().numpy())
                y.append(pred)

            if ret_params:
                params = {}
                params["dimgs"] = dimgs
                params["lambdas"] = lambdas
                params["y"] = y
                params["initial_pred"] = initial_pred
                return params


            if "-max" in method:
                dimage = np.max(np.abs(xp.cpu().numpy()[0][0] - dimgs[0][0]), 0)
            elif "-mean" in method:
                dimage = np.mean(np.abs(xp.cpu().numpy()[0][0] - dimgs[0][0]), 0)
            elif "-mm" in method:
                dimage = np.abs(dimgs[0][0][0] - dimgs[-1][0][0])
            elif "-int" in method:
                dimages = []
                for i in range(len(dimgs) - 1):
                    dimages.append(np.abs(dimgs[i][0][0] - dimgs[i + 1][0][0]))
                dimage = np.mean(dimages, 0)
            else:
                raise Exception("Unknown mode")

            dimage = clean(dimage)
            dimage = transforms.Resize((320,320))(torch.from_numpy(dimage).unsqueeze(0).unsqueeze(0)).squeeze(0)
            return dimage.numpy()
        
#####################   EXPLAINERS (Inherent)   ##################################################### 
#####################################################################################################

class Cam_explainer():
    """
    Class Activation Mapping (CAM) Inherent Interpretable Method
    """
    def __init__(self, model):
        """
        Initialize the CAM_explainer.
        """
        self.name = "Cam"
        self.model = model

    def get_attributions(self, input, target_label_idx):
        """
        Compute the attributions for the given input tensor and target label index.

        Parameters:
        - model (torch.nn.Module): The model for which attributions are computed.
        - input (torch.Tensor): The input tensor for which to compute attributions.
        - target_label_idx (int): The index of the target label.

        Returns:
        - attributions (numpy.ndarray): The computed attributions as a NumPy array.
        """
        attributions_lgc = self.model(input, return_cam="normal", labels=None)[:, target_label_idx] 
        upsamp_attr_lgc = LayerAttribution.interpolate(attributions_lgc.unsqueeze(0), input.shape[2:], interpolate_mode="nearest")

        return to_numpy(upsamp_attr_lgc).squeeze(0) 
    
class Calm_explainer():
    """
    Class Activation Latent Mapping (CALM) Inherent Interpretable Method
    """
    def __init__(self, model):
        """
        Initialize the CALM_explainer.
        """
        self.name = "Calm"
        self.model = model

    def get_attributions(self, input, target_label_idx):
        """
        Compute the attributions for the given input tensor and target label index.

        Parameters:
        - model (torch.nn.Module): The model for which attributions are computed.
        - input (torch.Tensor): The input tensor for which to compute attributions.
        - target_label_idx (int): The index of the target label.

        Returns:
        - attributions (numpy.ndarray): The computed attributions as a NumPy array.
        """
        if target_label_idx == 1:
            label = torch.ones(1,1, dtype=torch.int64 )
        else:
            label = torch.zeros(1,1, dtype=torch.int64 )

        #attributions_lgc = self.model(input, return_cam="normal", labels=None)[:, target_label_idx] 
        #attributions_lgc = self.model(input, return_cam="vanilla", labels=torch.ones(1,1, dtype=torch.int64 )).squeeze(0)
        #attributions_lgc = self.model(input, return_cam="vanilla-saliency", labels=torch.ones(1,1, dtype=torch.int64 ))
        attributions_lgc = self.model(input, return_cam="jointll", labels=label).squeeze(0)
        #print(attributions_lgc.shape)
        upsamp_attr_lgc = LayerAttribution.interpolate(attributions_lgc.unsqueeze(0), input.shape[2:], interpolate_mode="nearest")

        return to_numpy(upsamp_attr_lgc).squeeze(0)
    
class BCOS_explainer():
    """
    B-Cos Inherent Interpretable Method
    """
    def __init__(self, model):
        """
        Initialize the BCOS_explainer.
        """
        self.name = "B-Cos"
        self.explainer = InputXGradient(model)

    def get_attributions(self, input, target_label_idx):
        """
        Compute the attributions for the given input tensor and target label index.

        Parameters:
        - model (torch.nn.Module): The model for which attributions are computed.
        - input (torch.Tensor): The input tensor for which to compute attributions.
        - target_label_idx (int): The index of the target label.

        Returns:
        - attributions (numpy.ndarray): The computed attributions as a NumPy array.
        """
        input = torch.autograd.Variable(input, requires_grad=True)
        attributions = self.explainer.attribute(input, target=target_label_idx)

        return to_numpy(attributions).squeeze(0)
    
class BAGNET_explainer():
    """
    BAGNET Inherent Interpretable Method
    """
    def __init__(self, model, patchsize, device=None):
        """
        Initialize the BAGNET_explainer.
        """
        self.name = "Bagnet"
        self.model = model
        self.patchsize = patchsize
        if device is not None:
            self.device = device
        else: 
            self.device = torch.device("cpu")

    def get_attributions(self, input, target_label_idx):
        """
        Compute the attributions for the given input tensor and target label index.

        Parameters:
        - model (torch.nn.Module): The model for which attributions are computed.
        - input (torch.Tensor): The input tensor for which to compute attributions.
        - target_label_idx (int): The index of the target label.

        Returns:
        - attributions (numpy.ndarray): The computed attributions as a NumPy array.
        """
        print("attribute..")
        with torch.no_grad():
            input = input.cpu()
            # pad with zeros
            _, c, x, y = input.shape
            padded_image = np.zeros((c, x + self.patchsize - 1, y + self.patchsize - 1))
            padded_image[:, (self.patchsize-1)//2:(self.patchsize-1)//2 + x, (self.patchsize-1)//2:(self.patchsize-1)//2 + y] = input[0]
            input = padded_image[None].astype(np.float32)
            
            # turn to torch tensor
            input = torch.from_numpy(input).to(self.device)
            
            # extract patches
            patches = input.permute(0, 2, 3, 1)
            patches = patches.unfold(1, self.patchsize, 1).unfold(2, self.patchsize, 1)
            num_rows = patches.shape[1]
            num_cols = patches.shape[2]
            patches = patches.contiguous().view((-1, 1, self.patchsize, self.patchsize))

            # compute logits for each patch
            logits_list = []

            for batch_patches in torch.split(patches, 1000):
                logits = self.model(batch_patches)
                #print(logits.shape)
                logits = logits[:, target_label_idx]#[:, 0]
                logits_list.append(logits.data.cpu().numpy().copy())

            logits = np.hstack(logits_list)
            return np.expand_dims(logits.reshape((320, 320)), axis=0)