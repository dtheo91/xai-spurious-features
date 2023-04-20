# Import Captum Explainers
from captum.attr import Saliency
import torch

# Import own modules
from utils.train_utils import to_numpy

class InputGradient_explainer():
    def __init__(self, model, labels):
        self.explainer = Saliency(model)

    def get_attributions(self, input, target_label_idx):
        input = torch.autograd.Variable(input, requires_grad=True)
        attributions = self.explainer.attribute(input, target=target_label_idx)
        #if positive_only:
         #   upsamp_attr_lgc = upsamp_attr_lgc.clamp(0)
        return to_numpy(attributions).squeeze(0)