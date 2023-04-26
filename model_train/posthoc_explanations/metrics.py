import numpy as np
import torch
import matplotlib.pyplot as plt

# Import own modules
from utils.train_utils import to_numpy


def sstt(spu_attr, confounder, ratio):
    #'lime', 'GCam', 'GB', 'shap', 'gifsplanation','attrinet'
    # get confounder pixel positions
    confounder_pos = np.where(confounder == 1)
    confounder_pos_x = confounder_pos[0]
    confounder_pos_y = confounder_pos[1]
    num_founder_pixels = len(confounder_pos_y)
    confounder_pixels = list(zip(confounder_pos_x, confounder_pos_y))
    confounder_set = set(confounder_pixels)

    #select top 10% pixel with highest value
    all_attr_pixel = 320*320
    num_pixels = int(ratio * all_attr_pixel)

    pixel_importance = spu_attr

    idcs = np.argsort(pixel_importance.flatten())  # from smallest to biggest
    idcs = idcs[::-1]  # if we want the order biggest to smallest, we reverse the indices array
    idcs = idcs[:num_pixels]
    # Compute the corresponding masks for deleting pixels in the given order
    positions = np.array(np.unravel_index(idcs, pixel_importance.shape)).T  # first colum, h index, second column, w index
    attri_pos_x = positions[:, 0]
    attri_pos_y = positions[:, 1]
    top_attri_pixels = list(zip(attri_pos_x, attri_pos_y))
    top_attri_set = set(top_attri_pixels)
    inter_set = confounder_set.intersection(top_attri_set)
    hitts = len(inter_set)/num_founder_pixels
    #if hitts!=0 and plot_itsect == True:
     #   pixels = [list(item) for item in inter_set]
      #  pixels = np.asarray(pixels)
       # background = np.zeros((320, 320))
        #background[pixels[:, 0], pixels[:, 1]] = 255
        #img = Image.fromarray(background)
        #img = img.convert("L")
    return hitts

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

"""
class confounder_detection():
    def __init__(self, model, spu_dataloader, norm_dataloader, confounder, attr_methods, device, sign, figsize= (20,12)):
        self.ratio = 0.1
        self.model = model
        self.spu_dataloader = spu_dataloader
        self.norm_dataloader = norm_dataloader
        self.confounder = confounder
        self.attr_methods = attr_methods
        self.device = device
        self.label_idx = 0
        self.figsize = figsize
        self.sign = sign


    def get_sensitivity(self, num_samples):
        sensitivity_values = [[] for _ in range(len(self.attr_methods))]
        ncc_values = [[] for _ in range(len(self.attr_methods))]

        data_loader_cont = iter(self.spu_dataloader)
        data_loader_norm = iter(self.norm_dataloader)

        fig, axes = plt.subplots(nrows=len(self.attr_methods)+1, ncols=6, figsize=self.figsize)

        iterations = 0
        while iterations < num_samples:

            ############################################################
            ############################################################

            spu_data = next(data_loader_cont)
            norm_data = next(data_loader_norm)

            while spu_data['contaim_label'] != 1:
                spu_data = next(data_loader_cont)
                norm_data = next(data_loader_norm)

            spu_img = spu_data['img'].to(self.device)
            norm_img = norm_data['img'].to(self.device)

            ############################################################
            ############################################################

            spu_y_pred = torch.sigmoid(self.model(spu_img)).round()
            norm_y_pred = torch.sigmoid(self.model(norm_img)).round()

            if spu_y_pred != norm_y_pred:

                spu_img_norm = spu_img - torch.min(spu_img)
                spu_img_norm = spu_img_norm / torch.max(spu_img_norm)

                norm_img_norm = norm_img - torch.min(norm_img)
                norm_img_norm = norm_img_norm / torch.max(norm_img_norm)

                if iterations < 3: 
                    fig, _ = visualize_image_attr(attr=np.transpose(np.ones((1,320,320)) ,(1,2,0)),
                            original_image=np.transpose(spu_img_norm.detach().cpu().squeeze(0).numpy(),(1,2,0)),
                            method='original_image',
                            plt_fig_axis=(fig, axes[0][iterations]),
                            use_pyplot=False,
                            title=f"Pred: {int(spu_y_pred.item())}"
                            )
                    
                    fig, _ = visualize_image_attr(attr=np.transpose(np.ones((1,320,320)) ,(1,2,0)),
                            original_image=np.transpose(norm_img_norm.detach().cpu().squeeze(0).numpy(),(1,2,0)),
                            method='original_image',
                            plt_fig_axis=(fig, axes[0][iterations+3]),
                            use_pyplot=False,
                            title=f"Pred: {int(norm_y_pred.item())}"
                            )


                for l, explainer in enumerate(self.attr_methods):
                    if self.sign == "absolute_value":
                        spu_attr = np.abs(explainer.get_attributions(spu_img, self.label_idx))
                        norm_attr = np.abs(explainer.get_attributions(norm_img, self.label_idx))
                    elif self.sign == "positive":
                        spu_attr = explainer.get_attributions(spu_img, self.label_idx)
                        spu_attr[spu_attr < 0] = 0
                        norm_attr = explainer.get_attributions(norm_img, self.label_idx)
                        norm_attr[norm_attr < 0] = 0
                    elif self.sign == "all":
                        spu_attr = explainer.get_attributions(spu_img, self.label_idx)
                        norm_attr = explainer.get_attributions(norm_img, self.label_idx)
                    
                    if iterations < 3:
                        fig, _ = visualize_image_attr(attr=np.transpose(spu_attr,(1,2,0)),
                                                original_image=np.transpose(spu_img_norm.detach().cpu().squeeze(0).numpy(),(1,2,0)),
                                                method='heat_map',
                                                show_colorbar=True,
                                                sign="all",
                                                outlier_perc=1,
                                                plt_fig_axis=(fig, axes[l+1][iterations]),
                                                use_pyplot=False,
                                                title="Attribution"
                                                )  
                        
                        fig, _ = visualize_image_attr(attr=np.transpose(norm_attr,(1,2,0)),
                                                original_image=np.transpose(spu_img_norm.detach().cpu().squeeze(0).numpy(),(1,2,0)),
                                                method='heat_map',
                                                show_colorbar=True,
                                                sign="all",
                                                outlier_perc=1,
                                                plt_fig_axis=(fig, axes[l+1][iterations+3]),
                                                use_pyplot=False,
                                                title="Attribution"
                                                )  
                        

                    if iterations == 0:
                        axes[l+1][0].set_ylabel(explainer.name)
                    

                    spu_attr = to_numpy(spu_attr).squeeze(0)
                    hitts = sstt(spu_attr, confounder=self.confounder, ratio=self.ratio)
                    nccs = ncc(spu_attr, norm_attr)
                    ncc_values[l].append(nccs)
                    sensitivity_values[l].append(hitts)

                iterations += 1

        sensitivity_values = np.asarray(sensitivity_values)
        ncc_values = np.asarray(ncc_values)

        mean_ncc = np.mean(ncc_values, axis=1)
        mean_sensitivity = np.mean(sensitivity_values, axis=1)
        fig.tight_layout()

        print("mean_sensitivity", mean_sensitivity)
        print("mean_ncc", mean_ncc)

        return mean_sensitivity, mean_ncc
"""