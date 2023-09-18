import torch
import torch.nn.functional as F
import torch.nn as nn

def add_subclass_maps(cams, labels, superclass, mean=False, minmax=False):
    """
    Calculate and aggregate subclass maps for each input.

    Parameters:
    - cams (torch.Tensor): The class activation maps (CAMs) for the inputs.
    - labels (torch.Tensor): The predicted labels for the inputs.
    - superclass (List[List[int]]): A list containing lists of subclass labels for each superclass.
    - mean (bool): If True, calculate the mean of subclass maps (default is False).
    - minmax (bool): If True, normalize subclass maps to [0, 1] (default is False).

    Returns:
    - output (torch.Tensor): The aggregated subclass maps.
    """
    output = torch.zeros([cams.size(0), cams.size(2), cams.size(3)],
                         device=torch.device('cuda:0'))
    for i, (label, cam) in enumerate(zip(labels, cams)):
        subclass_labels = superclass[label.item()]
        for subclass_label in subclass_labels:
            score_map = cam[subclass_label]
            if mean:
                score_map = score_map / len(subclass_labels)
            elif minmax:
                score_map -= score_map.min()
                score_map /= score_map.max()
            else:
                score_map = cam[subclass_label]
            output[i] += score_map
    return output


def cam_saliency(cams):
    """
    Calculate saliency maps from class activation maps (CAMs).

    Parameters:
    - cams (torch.Tensor): The class activation maps (CAMs) for the inputs.

    Returns:
    - output (torch.Tensor): The saliency maps calculated from the CAMs.
    """
    output = torch.zeros([cams.size(0), cams.size(2), cams.size(3)],
                         device=torch.device('cpu'))
    for i, cam in enumerate(cams):
        for score_map in cam:
            score_map -= score_map.min()
            score_map /= score_map.max()
            output[i] += score_map
    return output


class UniversalProcess(object):
    def __init__(self, attribution_method):
        """
        Constructor for the UniversalProcess class.

        Parameters:
        - attribution_method (str): The attribution method to use for generating class activation maps (CAMs) and other computations.

        Returns:
        - None
        """
        self.attribution_method = attribution_method

        self.conv_last = None
        self.attention = None

    def set_layers(self, conv_last, attention):
        """
        Set the convolutional layer and attention maps for the UniversalProcess.

        Parameters:
        - conv_last (torch.nn.Module): The last convolutional layer of the model.
        - attention (torch.Tensor): The attention maps for the model.

        Returns:
        - None
        """
        self.conv_last = conv_last
        self.attention = attention

    def get_cam(self, f, f_former, labels,
                superclass=None, return_cam='vanilla'):
        """
        Get the class activation map (CAM) based on the specified return_cam type.

        Parameters:
        - f (torch.Tensor): The input tensor to the model.
        - f_former (torch.Tensor): The feature tensor from the former layer.
        - labels (torch.Tensor): The predicted labels for the input tensor.
        - superclass (Optional[int]): The superclass index (default is None).
        - return_cam (str): The type of CAM to return (default is 'vanilla').

        Returns:
        - cam (torch.Tensor): The class activation map (CAM) tensor.
        """
        batch_size = 1
        if return_cam == "normal":
            return f
        if return_cam == 'vanilla':
            cam = f[torch.arange(batch_size), labels]
        elif return_cam == 'vanilla-saliency':
            cam = cam_saliency(f)
        elif return_cam == 'vanilla-superclass':
            cam = add_subclass_maps(f, labels, superclass, minmax=True)
        elif return_cam == 'saliency':
            cam = self._latent_prior(f, f_former).squeeze(1)
        elif return_cam == 'gtcond':
            cam = self._latent_posterior(f, f_former)
            cam = cam[torch.arange(batch_size), labels]
        elif return_cam == 'gtcond-superclass':
            cam = self._latent_posterior(f, f_former)
            cam = add_subclass_maps(cam, labels, superclass)
        elif return_cam == 'gtcond-superclass-mean':
            cam = self._latent_posterior(f, f_former)
            cam = add_subclass_maps(cam, labels, superclass, mean=True)
        elif return_cam == 'jointll':
            cam = self._joint_likelihood(f, f_former)
            cam = cam[torch.arange(batch_size), labels]
        elif return_cam == 'jointll-superclass':
            cam = self._joint_likelihood(f, f_former)
            cam = add_subclass_maps(cam, labels, superclass)
        elif return_cam == 'jointll-superclass-mean':
            cam = self._joint_likelihood(f, f_former)
            cam = add_subclass_maps(cam, labels, superclass, mean=True)
        else:
            raise ValueError(
                f'Invalid score_map_process argument: {return_cam}')
        return cam

    def input_for_loss(self, f, f_former):
        """
        Compute inputs for loss function based on the attribution_method.

        Parameters:
        - f (torch.Tensor): The input tensor to the model.
        - f_former (torch.Tensor): The feature tensor from the former layer.

        Returns:
        - result (dict): A dictionary containing logits, probabilities, and inputs for loss computation.
        """
        probs = None
        logits = None
        if self.attribution_method == 'CALM-EM':
            latent_posterior = self._latent_posterior(f, f_former)
            latent_posterior = latent_posterior.detach()
            joint_likelihood = self._joint_likelihood(f, f_former,
                                                      is_log=True)
            inputs = latent_posterior * joint_likelihood
            inputs = inputs.sum(dim=[2, 3])
            probs, _ = self._likelihood(f, f_former)
            probs = probs.view(probs.size(0), -1)
        else:
            inputs, logits = self._likelihood(f, f_former, is_log=True)
            inputs = inputs.view(inputs.size(0), -1)
            logits = logits.view(logits.size(0), -1)
            if self.attribution_method == 'CALM-ML':
                probs, _ = self._likelihood(f, f_former, is_log=False)
                probs = probs.view(probs.size(0), -1)
            elif self.attribution_method == 'CAM':
                probs = F.softmax(logits, dim=1)
            else:
                raise ValueError('Invalid attribution_method argument: '
                                 f'{self.attribution_method}')

        return {'logits': logits, 'probs': probs, 
                'inputs': inputs}

    def _likelihood(self, f, f_former, is_log=False):
        """
        Calculate the likelihood p(y|x) based on the attribution_method.

        Parameters:
        - f (Tensor): The input tensor to the _likelihood method.
        - f_former (Tensor): The feature tensor from the former layer in the ResNet model.
        - is_log (bool): Whether to return the logarithm of the likelihood (default is False).

        Returns:
        - Tensor: The likelihood tensor based on the attribution_method.
        """
        if 'CALM' in self.attribution_method:
            joint_likelihood = self._joint_likelihood(f, f_former)
            #likelihood = joint_likelihood.sum(dim=[2, 3], keepdim=True) + 1e-10
            likelihood = joint_likelihood.sum(dim=[2, 3], keepdim=True)
            #print(f"max likelihood: {torch.max(likelihood)}")
            #print(f"min likelihood: {torch.min(likelihood)}")
            if torch.isnan(likelihood).any():
                print(f"NAN in likelihood: {torch.isnan(likelihood).any()}")
            if torch.isinf(likelihood).any():
                print(f"INF in likelihood: {torch.isinf(likelihood).any()}")
            likelihood = likelihood.log() if is_log else likelihood
            #print(f"max log likelihood: {torch.max(likelihood)}")
            #print(f"min log likelihood: {torch.min(likelihood)}")
            if torch.isnan(likelihood).any():
                print(f"NAN in log likelihood: {torch.isnan(likelihood).any()}")
            if torch.isinf(likelihood).any():
                print(f"INF in log likelihood: {torch.isinf(likelihood).any()}")

        elif self.attribution_method == 'CAM':
            f = F.adaptive_avg_pool2d(f, (1, 1))
            likelihood = F.log_softmax(f, dim=1) if is_log \
                         else F.softmax(f, dim=1)
        else:
            raise ValueError('Invalid attribution_method argument: '
                             f'{self.attribution_method}')
        return likelihood, f

    def _latent_prior(self, f, f_former, is_log=False):
        """
        Calculate the prior distribution over latent variables p(z|x).

        Parameters:
        - f (Tensor): The input tensor to the _latent_prior method. This parameter is not used in the method.
        - f_former (Tensor): The feature tensor from the former layer in the ResNet model.
        - is_log (bool): Whether to return the logarithm of the prior distribution (default is False).

        Returns:
        - Tensor: The prior distribution over latent variables p(z|x).
        """
        #print(f"max f_former: {torch.max(f_former)}")
        #print(f"min f_former: {torch.min(f_former)}")
        z = self.attention(f_former)
        #print(f"max z: {torch.max(z)}")
        #print(f"min z: {torch.min(z)}")
        batch_size, _, height, width = z.size()
        #print(f"nan in z: {torch.isnan(z).any()}")
        #print(f"nan in sum z: {torch.isnan(z.sum(dim=[2, 3], keepdim=True)).any()}")
        #print(f"inf in z sum: {torch.isinf(z.sum(dim=[2, 3], keepdim=True)).any()}")
        #print(f"min z sum: {torch.min(z.sum(dim=[2, 3], keepdim=True))}")
        #print(f"max z sum: {torch.max(z.sum(dim=[2, 3], keepdim=True))}")
        #print(f"z sum: {z.sum(dim=[2, 3], keepdim=True)}")
        #z = z / (z.sum(dim=[2, 3], keepdim=True).detach() + 1e-10)
        z = z / z.sum(dim=[2, 3], keepdim=True).detach()
        #print(f"max z: {torch.max(z)}")
        #print(f"min z: {torch.min(z)}")
        if is_log:
            z[z < 1e-8] += 1e-8
            z = z.log()
            #print(f"max log z: {torch.max(z)}")
            #print(f"min log z: {torch.min(z)}")

        return z

    def _latent_posterior(self, f, f_former):
        """
        Calculate the posterior distribution over latent variables p(z|x,y).

        Parameters:
        - f (Tensor): The input tensor to the _latent_posterior method, representing the feature tensor from the current layer in the ResNet model.
        - f_former (Tensor): The feature tensor from the former layer in the ResNet model.

        Returns:
        - Tensor: The posterior distribution over latent variables p(z|x,y).
        """
        numerator = self._joint_likelihood(f, f_former)
        denominator, _ = self._likelihood(f, f_former)
        latent_posterior = numerator / (denominator + 1e-10)
        return latent_posterior

    def _conditional_likelihood(self, f, is_log=False):
        """
        Calculate the conditional likelihood distribution p(y|x,z).

        Parameters:
        - f (Tensor): The input tensor to the _conditional_likelihood method, representing the feature tensor from the current layer in the ResNet model.
        - is_log (bool): A flag indicating whether to calculate the log-probabilities or raw probabilities (default is False).

        Returns:
        - Tensor: The conditional likelihood distribution p(y|x,z).
        """
        #print(f"Input to conditional likelihood: {f}")
        #print(f"is_log: {is_log}")
        conditional_likelihood = F.log_softmax(f, dim=1) if is_log \
            else F.softmax(f, dim=1)
        return conditional_likelihood

    def _joint_likelihood(self, f, f_former, is_log=False):
        """
        Calculate the joint likelihood distribution p(y,z|x).

        Parameters:
        - f (Tensor): The input tensor to the _joint_likelihood method, representing the feature tensor from the current layer in the ResNet model.
        - f_former (Tensor): The input tensor to the _joint_likelihood method, representing the feature tensor from the former layer in the ResNet model.
        - is_log (bool): A flag indicating whether to calculate the log-probabilities or raw probabilities (default is False).

        Returns:
        - Tensor: The joint likelihood distribution p(y,z|x).
        """
        #print(f"Input to joint likelihood MAXIMUM: {torch.max(f)}")
        #print(f"Input to joint likelihood MINIMUM: {torch.min(f)}")
        conditional_likelihood = self._conditional_likelihood(f, is_log)
        #print(f"Conditional likelihood: {conditional_likelihood}")
        if torch.isnan(conditional_likelihood).any():
            print("Conditional likelihood is nan")
        if torch.isinf(conditional_likelihood).any():
            print("Conditional likelihood is inf")
        latent_prior = self._latent_prior(None, f_former, is_log)
        if torch.isnan(latent_prior).any():
            print("Latent prior is nan")
        if torch.isinf(latent_prior).any():
            print("Latent prior is inf")
        #print(f"Latent prior: {latent_prior}")
        joint_likelihood = conditional_likelihood + latent_prior \
            if is_log else \
            conditional_likelihood * latent_prior
        #print(f"Joint likelihood: {joint_likelihood}")
        if torch.isnan(joint_likelihood).any():
            print("Joint likelihood is nan")
        if torch.isinf(joint_likelihood).any():
            print("Joint likelihood is inf")
        return joint_likelihood

def initialize_weights(modules, init_mode):
    """
    Initialize the weights of the given modules based on the specified initialization mode.

    Parameters:
    - modules (Iterable[nn.Module]): A list or iterable of PyTorch modules whose weights need to be initialized.
    - init_mode (str): The initialization mode to use for the weights. Options are 'he' for He initialization,
                       'xavier' for Xavier initialization, or any other value will raise a ValueError.

    Returns:
    - None
    """
    for m in modules:
        if isinstance(m, nn.Conv2d):
            if init_mode == 'he':
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
            elif init_mode == 'xavier':
                nn.init.xavier_uniform_(m.weight.data)
            else:
                raise ValueError('Invalid init_mode {}'.format(init_mode))
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.01)
            nn.init.constant_(m.bias, 0)

class Bottleneck(nn.Module):
    """
    Bottleneck block for ResNet.
    """
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None,
                 base_width=64):
        """
        Bottleneck block constructor.

        Parameters:
        - inplanes (int): The number of input channels to the Bottleneck block.
        - planes (int): The number of output channels (planes) from the Bottleneck block.
        - stride (int): The stride used in the Bottleneck block (default is 1).
        - downsample (Optional[nn.Module]): The downsample module used in the Bottleneck block (default is None).
        - groups (int): The number of groups for the Bottleneck block (default is 1).
        - base_width (int): The base width for the Bottleneck block (default is 64).

        Returns:
        - None
        """
        super(Bottleneck, self).__init__()
        width = int(planes * (base_width / 64.))
        self.conv1 = nn.Conv2d(inplanes, width, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3,
                               stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        self.conv3 = nn.Conv2d(width, planes * self.expansion, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        """
        Forward pass of the Bottleneck block.

        Parameters:
        - x (Tensor): The input tensor to the Bottleneck block.

        Returns:
        - output (Tensor): The output tensor from the Bottleneck block.
        """
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out

class ResNet(nn.Module):
    def __init__(self, block, layers, num_classes=1,
                 large_feature_map=False, attribution_method='CAM',
                 **kwargs):
        """
        ResNet constructor.

        Parameters:
        - block (nn.Module): The type of block (BasicBlock or Bottleneck) to use in the ResNet model.
        - layers (List[int]): The list of numbers of layers in each block of the ResNet model.
        - num_classes (int): The number of output classes (default is 1).
        - large_feature_map (bool): If True, set stride for layer3 to 1; otherwise, set it to 2 (default is False).
        - attribution_method (str): The attribution method to use for calculating class activation maps (default is 'CAM').
        - kwargs: Additional keyword arguments.

        Returns:
        - None
        """
        super(ResNet, self).__init__()

        stride_l3 = 1 if large_feature_map else 2
        self.inplanes = 64
        self.num_classes = num_classes
        self.block = block
        self.attribution_method = attribution_method
        self.process = UniversalProcess(attribution_method)

        self.conv1 = nn.Conv2d(
            3, self.inplanes, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, layers[0], stride=1)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=stride_l3)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        self.conv_last = nn.Conv2d(
            512 * block.expansion, num_classes, kernel_size=1)
        
        if attribution_method != 'CAM':
            self.attention = self._get_attention()
        else: 
            self.attention = None

        initialize_weights(self.modules(), init_mode='xavier') #he
        self.process.set_layers(self.conv_last, self.attention)

    def forward(self, x, labels=None, superclass=None, return_cam=False):
        """
        Forward pass of the ResNet model.

        Parameters:
        - x (torch.Tensor): The input tensor to the ResNet model.
        - labels (torch.Tensor): The target labels (default is None).
        - superclass (List[List[int]]): A list containing lists of subclass labels for each superclass (default is None).
        - return_cam (bool): If True, return class activation maps (default is False).

        Returns:
        - Dict or torch.Tensor: The output of the forward pass depending on the value of return_cam.
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        f_former = self.layer4(x)
        if torch.isnan(f_former).any():
            print("f_former is nan")
        if torch.isinf(f_former).any():
            print("f_former is inf")
        f = self.conv_last(f_former)
        if torch.isnan(f).any():
            print("f is nan")
        if torch.isinf(f).any():
            print("f is inf")
        #print(f"Conv last: {f}")

        if return_cam:
            f = f.detach()
            f_former = f_former.detach()
            cams = self.process.get_cam(f, f_former, labels,
                                        superclass, return_cam)
            return cams
        else:
            inputs = self.process.input_for_loss(f, f_former)
            return {'logits': inputs['logits'],
                    'probs': inputs['probs'],
                    'features': inputs['inputs']}

    def _make_layer(self, block, planes, blocks, stride):
        """
        Create a layer with multiple blocks.

        Parameters:
        - block (nn.Module): The type of block (BasicBlock or Bottleneck) to use in the ResNet model.
        - planes (int): The number of output channels in each block.
        - blocks (int): The number of blocks in the layer.
        - stride (int): The stride value for the layer.

        Returns:
        - nn.Sequential: The layer containing multiple blocks.
        """
        layers = self._layer(block, planes, blocks, stride)
        return nn.Sequential(*layers)

    def _layer(self, block, planes, blocks, stride):
        """
        Create a list of blocks for a layer.

        Parameters:
        - block (nn.Module): The type of block (BasicBlock or Bottleneck) to use in the ResNet model.
        - planes (int): The number of output channels in each block.
        - blocks (int): The number of blocks in the layer.
        - stride (int): The stride value for the layer.

        Returns:
        - List[nn.Module]: The list of blocks in the layer.
        """
        downsample = get_downsampling_layer(
            self.inplanes, block, planes, stride)

        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return layers

    def _get_attention(self):
        """
        Create the attention module for the ResNet model.

        Returns:
        - nn.Sequential: The attention module.
        """
        return nn.Sequential(
                nn.Conv2d(512 * self.block.expansion, 1, kernel_size=1),
                nn.ReLU(inplace=True),
        )


def get_downsampling_layer(inplanes, block, planes, stride):
    """
    Get the downsampling layer used in ResNet.

    Parameters:
    - inplanes (int): The number of input channels to the downsampling layer.
    - block (nn.Module): The type of block (BasicBlock or Bottleneck) used in the ResNet model.
    - planes (int): The number of output channels in each block of the ResNet model.
    - stride (int): The stride value for the downsampling layer.

    Returns:
    - nn.Sequential or None: The downsampling layer as a sequential module, or None if no downsampling is needed.
    """
    outplanes = planes * block.expansion
    if stride == 1 and inplanes == outplanes:
        return
    else:
        return nn.Sequential(
            nn.Conv2d(inplanes, outplanes, 1, stride, bias=False),
            nn.BatchNorm2d(outplanes),
        )

def calm_resnet50(pretrained=False, pretrained_path=None, **kwargs):
    """
    Create a CALM-ResNet50 model.

    Parameters:
    - pretrained (bool): If True, load pre-trained weights (default is False).
    - pretrained_path (str): Path to the pre-trained weights file (default is None).
    - kwargs: Additional keyword arguments to pass to the ResNet constructor.

    Returns:
    - ResNet: The CALM-ResNet50 model.
    """
    model = ResNet(Bottleneck, [3, 4, 6, 3], **kwargs)
    return model