# Import Captum Explainers
from captum.attr import Saliency, GuidedBackprop, IntegratedGradients, LRP, InputXGradient
from captum.attr import GuidedGradCam, LayerGradCam
from captum.attr import LayerAttribution, NoiseTunnel
from captum.attr import Lime, DeepLiftShap, ShapleyValueSampling, Occlusion, DeepLift

from skimage.segmentation import slic, quickshift, felzenszwalb, watershed, morphological_chan_vese, inverse_gaussian_gradient
from skimage.color import gray2rgb
import skimage

import torchxrayvision as xrv

import torch
from torchvision import transforms
import torch.nn as nn
import numpy as np
from torch.nn import functional as F

# Import own modules
from utils.train_utils import to_numpy

#####################   EXPLAINERS (GRADIENT METHODS)   ##########################
###################################################################################

class InputGradient_explainer():
    def __init__(self, model, noise=False, nt_samples=50, nt_type="smoothgrad"):
        self.explainer = Saliency(model)
        self.name = "Input Gradient"
        self.noise = noise
        self.nt_samples = nt_samples
        self.nt_type = nt_type

        if self.noise:
            self.explainer = NoiseTunnel(self.explainer)
            self.name = "SmoothGrad"

    def get_attributions(self, input, target_label_idx):
        input = torch.autograd.Variable(input, requires_grad=True)
        if self.noise:
            attributions = self.explainer.attribute(input, target=target_label_idx, abs=False, nt_type=self.nt_type, nt_samples=self.nt_samples, stdevs=input.std().item())
        else:
            attributions = self.explainer.attribute(input, target=target_label_idx, abs=False)

        return to_numpy(attributions).squeeze(0)

###############################################################
###############################################################

class IntegratedGradient_explainer():
    def __init__(self, model, noise=False, nt_samples=5, nt_type="smoothgrad"):
        self.explainer = IntegratedGradients(model, multiply_by_inputs=True)
        self.name = "Integrated Gradient"
        self.noise = noise
        self.nt_samples = nt_samples
        self.nt_type = nt_type

        if self.noise:
            self.explainer = NoiseTunnel(self.explainer)
            self.name = self.name + " ("+self.nt_type +"-"+ str(self.nt_samples)+")"

    def get_attributions(self, input, target_label_idx):
        input = torch.autograd.Variable(input, requires_grad=True)
        if self.noise:
            attributions = self.explainer.attribute(input, target=target_label_idx, nt_type=self.nt_type, nt_samples=self.nt_samples)
        else:
            attributions = self.explainer.attribute(input, target=target_label_idx, n_steps=10)

        return to_numpy(attributions).squeeze(0)

###############################################################
###############################################################
    
class DeepLiftShap_explainer():
    def __init__(self, model):
        self.explainer = DeepLiftShap(model)
        self.name = "DeepLiftShap"

    def get_attributions(self, input, target_label_idx):
        input = torch.autograd.Variable(input, requires_grad=True)
        attributions_lgc = self.explainer.attribute(input, target=target_label_idx, baselines=torch.zeros_like(input))

        return to_numpy(attributions_lgc).squeeze(0)
    
class DeepLift_explainer():
    def __init__(self, model):
        self.explainer = DeepLift(model)
        self.name = "DeepLift"

    def get_attributions(self, input, target_label_idx):
        input = torch.autograd.Variable(input, requires_grad=True)
        attributions_lgc = self.explainer.attribute(input, target=target_label_idx)

        return to_numpy(attributions_lgc).squeeze(0)

###############################################################
###############################################################

class GuidedBackprop_explainer():
    def __init__(self, model, noise=False, nt_samples=50, nt_type="smoothgrad"):
        self.explainer = GuidedBackprop(model)
        self.name = "Guided Backprop"
        self.noise = noise
        self.nt_samples = nt_samples
        self.nt_type = nt_type

        if self.noise:
            self.explainer = NoiseTunnel(self.explainer)
            self.name = self.name + " ("+ self.nt_type +"-"+ str(self.nt_samples)+")"

    def get_attributions(self, input, target_label_idx):
        input = torch.autograd.Variable(input, requires_grad=True)
        if self.noise:
            attributions_lgc = self.explainer.attribute(input, target=target_label_idx, nt_type=self.nt_type, nt_samples=self.nt_samples)
        else:
            attributions_lgc = self.explainer.attribute(input, target=target_label_idx)

        return to_numpy(attributions_lgc).squeeze(0)

###############################################################
###############################################################

class LRP_explainer():
    def __init__(self, model, noise=False, nt_samples=50, nt_type="smoothgrad"):
        self.explainer = LRP(model)
        self.name = "LRP"
        self.noise = noise
        self.nt_samples = nt_samples
        self.nt_type = nt_type

        if self.noise:
            self.explainer = NoiseTunnel(self.explainer)
            self.name = self.name + " ("+self.nt_type +"-"+ str(self.nt_samples)+")"

    def get_attributions(self, input, target_label_idx):
        if self.noise:
            attributions_lgc = self.explainer.attribute(input, target=target_label_idx, nt_type=self.nt_type, nt_samples=self.nt_samples)
        else:
            attributions_lgc = self.explainer.attribute(input, target=target_label_idx)



        return to_numpy(attributions_lgc).squeeze(0)
    
############################################################################################################
############################################################################################################

class InputXGradient_explainer():
    def __init__(self, model, noise=False, nt_samples=50, nt_type="smoothgrad"):
        self.explainer = InputXGradient(model)
        self.name = "Input X Gradient"
        self.noise = noise
        self.nt_samples = nt_samples
        self.nt_type = nt_type

        if self.noise:
            self.explainer = NoiseTunnel(self.explainer)
            self.name = self.name + " ("+self.nt_type +"-"+ str(self.nt_samples)+")"

    def get_attributions(self, input, target_label_idx):
        input = torch.autograd.Variable(input, requires_grad=True)
        if self.noise:
            attributions = self.explainer.attribute(input, target=target_label_idx, nt_type=self.nt_type, nt_samples=self.nt_samples)
        else:
            attributions = self.explainer.attribute(input, target=target_label_idx)

        return to_numpy(attributions).squeeze(0)

#####################   EXPLAINERS - (CAM-BASED)   #############################################
####################################################################################################

class GCam_explainer():
    def __init__(self, model, layer):
        self.explainer = LayerGradCam(model, layer)
        self.name = "GradCam"

    def get_attributions(self, input, target_label_idx):
        input = torch.autograd.Variable(input, requires_grad=True)
        attributions_lgc = self.explainer.attribute(input, target=target_label_idx)
        upsamp_attr_lgc = LayerAttribution.interpolate(attributions_lgc, input.shape[2:], interpolate_mode="nearest")

        return to_numpy(upsamp_attr_lgc).squeeze(0)

###############################################################
###############################################################

class GuidedGCam_explainer():
    def __init__(self, model, layer):
        self.explainer = GuidedGradCam(model, layer)
        self.name = "Guided GradCam"

    def get_attributions(self, input, target_label_idx):
        input = torch.autograd.Variable(input, requires_grad=True)
        attributions_lgc = self.explainer.attribute(input, interpolate_mode="nearest")

        return to_numpy(attributions_lgc).squeeze(0)

#####################   EXPLAINERS - (PERTURBATION-BASED)   ##########################
####################################################################################################

class ShapleyValues_explainer():
    def __init__(self, model, mask, own_mask=None, device=None):
        self.explainer = ShapleyValueSampling(model)
        self.name = "Shap"
        self.mask = mask
        self.own_mask = own_mask
        if device is not None:
            self.device = device
        else: 
            self.device = torch.device("cpu")

    def get_attributions(self, input, target_label_idx):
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
    
        attributions = self.explainer.attribute(input, target=target_label_idx, feature_mask=torch.from_numpy(mask).to(self.device), show_progress=False, n_samples=20)
        return to_numpy(attributions).squeeze(0)

###############################################################
###############################################################

class Lime_explainer():
    def __init__(self, model, mask, own_mask=None, device=None):
        self.explainer = Lime(model)
        self.name = "Lime"
        self.mask = mask
        self.own_mask = own_mask
        if device is not None:
            self.device = device
        else: 
            self.device = torch.device("cpu")

    def get_attributions(self, input, target_label_idx):
        #img = np.transpose(input.squeeze(0).numpy(), (1,2,0))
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

        attributions = self.explainer.attribute(input, target=target_label_idx, feature_mask=torch.from_numpy(mask).to(self.device), show_progress=False, n_samples=200)
        return to_numpy(attributions).squeeze(0)
    
###############################################################
###############################################################

class Occlusion_explainer():
    def __init__(self, model, device=None):
        self.explainer = Occlusion(model)
        self.name = "Occlusion"
        if device is not None:
            self.device = device
        else: 
            self.device = torch.device("cpu")

    def get_attributions(self, input, target_label_idx):
        attributions = self.explainer.attribute(input, target=target_label_idx, sliding_window_shapes=(1,20,20), strides=20, show_progress=False)
        return to_numpy(attributions).squeeze(0)
    
###############################################################
###############################################################

# TODO: Implement RISE
    

#####################   EXPLAINERS (Counterfactual)   ############################################### 
#####################################################################################################

# Adapt from https://github.com/mlmed/gifsplanation/blob/main/gif-attributionmaps.ipynb

class gif_explainer():
    def __init__(self, model):
        self.ae = xrv.autoencoders.ResNetAE(weights="101-elastic") #.cuda()
        self.model = model
        self.name = "GIFexplainer (ResNetAE)"

    def get_attributions(self, input, target_label_idx, positive_only=False):
        input = transforms.Resize((224, 224))(input)
        attr = self.compute_attribution(input, self.model, target_label_idx, ae=self.ae)
        return attr


    def thresholdf(self, x, percentile):
        return x * (x > np.percentile(x, percentile))


    def compute_attribution(self, image, model, target_label_idx, ret_params=False, fixrange=None, p=0.0, ae=None,
                            sigma=0, threshold=False):

        image = image.clone().detach()
        image_shape = image.shape[-2:]
        image = image * 1024

        def clean(saliency):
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