import numpy as np
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

from typing import Type, Any, Callable, Union, List, Optional
from utils.train_utils import to_numpy

##############################################################################################################
##############################################################################################################
##############################################################################################################
# BCOS UTILS

class MyAdaptiveAvgPool2d(nn.AdaptiveAvgPool2d):
    """
    MyAdaptiveAvgPool2d class.
    """
    def __init__(self, output_size):
        """
        Same as AdaptiveAvgPool2d, with saving the shape for matrix upscaling.
        Args:
            output_size: Adaptive size of the output.
        """
        super().__init__(output_size)
        self.shape = None

    def forward(self, in_tensor):
        """
        Forward pass of the BcosConv2d layer.

        Parameters:
        - in_tensor (Tensor): The input tensor to the BcosConv2d layer.

        Returns:
        - out (Tensor): The output tensor after applying the BcosConv2d layer.
        """
        self.shape = in_tensor.shape[-2:]
        return super().forward(in_tensor)

class FinalLayer(nn.Module):
    """
    Final layer of the B-cos model.
    """
    def __init__(self, norm=1, bias=-5):
        """
        Used to add a bias and a temperature scaling to the final output of a particular model.
        Args:
            norm: inverse temperature, i.e., T^{-1}
            bias: constant shift in logit space for all classes.
        """
        super().__init__()
        assert norm != 0, "Norm 0 means average pooling in the last layer of the old trainer. " \
                          "Please add size.prod() of final layer as img_size_norm to exp_params."
        self.norm = norm
        self.bias = bias

    def forward(self, in_tensor):
        """
        Forward pass of the BcosConv2d layer.

        Parameters:
        - in_tensor (Tensor): The input tensor to the BcosConv2d layer.

        Returns:
        - out (Tensor): The output tensor after applying the BcosConv2d layer.
        """
        out = (in_tensor.view(*in_tensor.shape[:2])/self.norm + self.bias)
        return out
    
def grad_to_img(img, linear_mapping, smooth=15, alpha_percentile=99.5):
    """
    Computing color image from dynamic linear mapping of B-cos models.
    Args:
        img: Original input image (encoded with 6 color channels)
        linear_mapping: linear mapping W_{1\rightarrow l} of the B-cos model
        smooth: kernel size for smoothing the alpha values
        alpha_percentile: cut-off percentile for the alpha value
    Returns:
        image explanation of the B-cos model
    """
    # shape of img and linmap is [C, H, W], summing over first dimension gives the contribution map per location
    contribs = (img * linear_mapping).sum(0, keepdim=True)
    contribs = contribs[0]
    # Normalise each pixel vector (r, g, b, 1-r, 1-g, 1-b) s.t. max entry is 1, maintaining direction
    rgb_grad = (linear_mapping / (linear_mapping.abs().max(0, keepdim=True)[0] + 1e-12))
    # clip off values below 0 (i.e., set negatively weighted channels to 0 weighting)
    rgb_grad = rgb_grad.clamp(0)
    # normalise s.t. each pair (e.g., r and 1-r) sums to 1 and only use resulting rgb values
    rgb_grad = to_numpy(rgb_grad[:3] / (rgb_grad[:3] + rgb_grad[3:]+1e-12))

    # Set alpha value to the strength (L2 norm) of each location's gradient
    alpha = (linear_mapping.norm(p=2, dim=0, keepdim=True))
    # Only show positive contributions
    alpha = torch.where(contribs[None] < 0, torch.zeros_like(alpha) + 1e-12, alpha)
    if smooth:
        alpha = F.avg_pool2d(alpha, smooth, stride=1, padding=(smooth-1)//2)
    alpha = to_numpy(alpha)
    alpha = (alpha / np.percentile(alpha, alpha_percentile)).clip(0, 1)

    rgb_grad = np.concatenate([rgb_grad, alpha], axis=0)
    # Reshaping to [H, W, C]
    grad_image = rgb_grad.transpose((1, 2, 0))
    return grad_image

##############################################################################################################
##############################################################################################################
##############################################################################################################
# BCOS Convolutional Layer

class NormedConv2d(nn.Conv2d):
    """
    Standard 2D convolution, but with unit norm weights.
    """
    def forward(self, in_tensor):
        shape = self.weight.shape
        w = self.weight.view(shape[0], -1)
        w = w/(w.norm(p=2, dim=1, keepdim=True))
        return F.conv2d(in_tensor, w.view(shape),
                        self.bias, self.stride, self.padding, self.dilation, self.groups)


class BcosConv2d(nn.Module):
    """
    B-cos convolutional layer.
    """
    def __init__(self, inc, outc, kernel_size=1, stride=1, padding=0, max_out=2, b=2,
                 scale=None, scale_fact=100, **kwargs):
        """
        BcosConv2d constructor.

        Parameters:
        - inc (int): The number of input channels to the BcosConv2d layer.
        - outc (int): The number of output channels from the BcosConv2d layer.
        - kernel_size (int or tuple): The size of the convolutional kernel (default is 1).
        - stride (int): The stride of the convolution (default is 1).
        - padding (int): The padding applied to the input (default is 0).
        - max_out (int): The maximum number of outputs (default is 2).
        - b (int): The value of b (default is 2).
        - scale (float): The scale value (default is None).
        - scale_fact (int): The scale factor (default is 100).

        Returns:
        - None
        """
        super().__init__()
        
        ks = kernel_size
        self.stride = stride
        self.linear = NormedConv2d(inc, outc * max_out, ks, stride, padding, 1, 1, bias=False)
        self.outc = outc * max_out
        self.b = b
        self.max_out = max_out
        self.inc = inc
        self.kernel_size = ks
        self.kssq = ks**2 if not isinstance(ks, tuple) else np.prod(ks)
        self.padding = padding
        self.detach = False
        if scale is None:
            ks_scale = ks if not isinstance(ks, tuple) else np.sqrt(np.prod(ks))
            self.scale = (ks_scale * np.sqrt(self.inc)) / scale_fact
        else:
            self.scale = scale

    def forward(self, in_tensor):
        """
        In the case of B=2, we do not have to explicitly calculate the cosine term.
        Args:
            in_tensor: Input tensor. Expected shape: (B, C, H, W)
        Returns:
            BcosConv2d output on the input tensor.
        """
        if self.b == 2:
            return self.fwd_2(in_tensor)
        return self.fwd_b(in_tensor)

    def explanation_mode(self, detach=True):
        """
        Enter 'explanation mode' by setting self.explain and self.detach.
        Args:
            detach: Whether to 'detach' the weight matrix from the computational graph so that it is not
                            taken into account in the backward pass.
        Returns: None
        """
        self.detach = detach

    def fwd_b(self, in_tensor):
        """
        Forward pass of the BcosConv2d layer.

        Parameters:
        - in_tensor (Tensor): The input tensor to the BcosConv2d layer.

        Returns:
        - out (Tensor): The output tensor after applying the BcosConv2d layer with additional calculations.
        """
        # Simple linear layer
        out = self.linear(in_tensor)
        bs, _, h, w = out.shape

        # MaxOut computation
        if self.max_out > 1:
            bs, _, h, w = out.shape
            out = out.view(bs, -1, self.max_out, h, w)
            out = out.max(dim=2, keepdim=False)[0]

        # If B=1, no further calculation necessary.
        if self.b == 1:
            return out / self.scale

        # Calculating the norm of input patches. Use average pooling and upscale by kernel size.
        norm = (F.avg_pool2d((in_tensor ** 2).sum(1, keepdim=True), self.kernel_size, padding=self.padding,
                             stride=self.stride) * self.kssq + 1e-6  # stabilising term
                ).sqrt_()

        # get absolute value of cos
        # TODO: unnecessary doubling of stabilising term. Only affects CIFAR10 experiments in the paper.
        abs_cos = (out / norm).abs() + 1e-6

        # In order to compute the explanations, we detach the dynamically calculated scaling from the graph.
        if self.detach:
            abs_cos = abs_cos.detach()

        # additional factor of cos^(b-1) s.t. in total we have norm * cos^b with original sign
        out = out * abs_cos.pow(self.b-1)
        return out / self.scale

    def fwd_2(self, in_tensor):
        """
        Forward pass of the BcosConv2d layer with an alternative calculation approach.

        Parameters:
        - in_tensor (Tensor): The input tensor to the BcosConv2d layer.

        Returns:
        - out (Tensor): The output tensor after applying the BcosConv2d layer with additional calculations.
        """
        # Simple linear layer
        out = self.linear(in_tensor)

        # MaxOut computation
        if self.max_out > 1:
            bs, _, h, w = out.shape
            out = out.view(bs, -1, self.max_out, h, w)
            out = out.max(dim=2, keepdim=False)[0]

        # Calculating the norm of input patches. Use average pooling and upscale by kernel size.
        # TODO: implement directly as F.sum_pool2d...
        norm = (F.avg_pool2d((in_tensor ** 2).sum(1, keepdim=True), self.kernel_size, padding=self.padding,
                                    stride=self.stride) * self.kssq + 1e-6  # stabilising term
                ).sqrt_()

        # In order to compute the explanations, we detach the dynamically calculated scaling from the graph.
        if self.detach:
            out = (out * out.abs().detach())
            norm = norm.detach()
        else:
            out = (out * out.abs())

        return out / (norm * self.scale)

##############################################################################################################
##############################################################################################################
##############################################################################################################
# RESNET Architecture

def conv3x3(in_planes: int, out_planes: int, stride: int = 1, dilation: int = 1) -> BcosConv2d:
    """3x3 convolution with padding"""
    return BcosConv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1)


def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> BcosConv2d:
    """1x1 convolution"""
    return BcosConv2d(in_planes, out_planes, kernel_size=1, stride=stride)


class BasicBlock(nn.Module):
    """
    BasicBlock class.
    """
    expansion: int = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
        norm_layer: Optional[Callable[..., nn.Module]] = None,
        short_cat=False
    ) -> None:
        """
        BasicBlock constructor.

        Parameters:
        - inplanes (int): The number of input channels to the BasicBlock.
        - planes (int): The number of output channels (planes) from the BasicBlock.
        - stride (int): The stride used in the BasicBlock (default is 1).
        - downsample (Optional[nn.Module]): The downsample module used in the BasicBlock (default is None).
        - groups (int): The number of groups for the BasicBlock (default is 1).
        - base_width (int): The base width for the BasicBlock (default is 64).
        - dilation (int): The dilation rate for the BasicBlock (default is 1).
        - norm_layer (Optional[Callable[..., nn.Module]]): The normalization layer to use in the BasicBlock (default is nn.BatchNorm2d).

        Returns:
        - None
        """
        super(BasicBlock, self).__init__()
        # Both self.conv1 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.conv2 = conv3x3(planes, planes)
        self.downsample = downsample
        self.stride = stride
        self.short_cat = BcosConv2d(2 * planes, planes) if short_cat else None

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass of the Basicblock.

        Parameters:
        - x (Tensor): The input tensor to the Basicblock.

        Returns:
        - output (Tensor): The output tensor from the Basicblock.
        """
        identity = x

        out = self.conv1(x)

        out = self.conv2(out)

        if self.downsample is not None:
            identity = self.downsample(x)
        if self.short_cat is not None:
            out = self.short_cat(torch.cat([out, identity], dim=1))
        else:
            out += identity

        return out


class Bottleneck(nn.Module):
    """
    Bottleneck block class.
    """
    # Bottleneck in torchvision places the stride for downsampling at 3x3 convolution(self.conv2)
    # while original implementation places the stride at the first 1x1 convolution(self.conv1)
    # according to "Deep residual learning for image recognition"https://arxiv.org/abs/1512.03385.
    # This variant is also known as ResNet V1.5 and improves accuracy according to
    # https://ngc.nvidia.com/catalog/model-scripts/nvidia:resnet_50_v1_5_for_pytorch.

    expansion: int = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
        norm_layer: Optional[Callable[..., nn.Module]] = None,
        short_cat = False
    ) -> None:
        """
        Bottleneck block constructor.

        Parameters:
        - inplanes (int): The number of input channels to the Bottleneck block.
        - planes (int): The number of output channels (planes) from the Bottleneck block.
        - stride (int): The stride used in the Bottleneck block (default is 1).
        - downsample (Optional[nn.Module]): The downsample module used in the Bottleneck block (default is None).
        - groups (int): The number of groups for the Bottleneck block (default is 1).
        - base_width (int): The base width for the Bottleneck block (default is 64).
        - dilation (int): The dilation rate for the Bottleneck block (default is 1).
        - norm_layer (Optional[Callable[..., nn.Module]]): The normalization layer to use in the Bottleneck block (default is nn.BatchNorm2d).
        - short_cat (bool): If True, use short concatenation (default is False).

        Returns:
        - None
        """
        super(Bottleneck, self).__init__()
        width = int(planes * (base_width / 64.)) * groups
        # Both self.conv2 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv1x1(inplanes, width)
        self.conv2 = conv3x3(width, width, stride)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.downsample = downsample
        self.stride = stride
        self.short_cat = BcosConv2d(2 * planes * self.expansion, planes * self.expansion) if short_cat else None

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass of the Bottleneck block.

        Parameters:
        - x (Tensor): The input tensor to the Bottleneck block.

        Returns:
        - output (Tensor): The output tensor from the Bottleneck block.
        """
        identity = x

        out = self.conv1(x)

        out = self.conv2(out)

        out = self.conv3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        if self.short_cat is not None:
            out = self.short_cat(torch.cat([out, identity], dim=1))
        else:
            out += identity

        return out


class ResNet(nn.Module):

    def __init__(
        self,
        block: Type[Union[BasicBlock, Bottleneck]],
        layers: List[int],
        num_classes: int = 1,
        zero_init_residual: bool = False,
        groups: int = 1,
        width_per_group: int = 64,
        replace_stride_with_dilation: Optional[List[bool]] = None,
        norm_layer: Optional[Callable[..., nn.Module]] = None,
        short_cat: bool = False
    ) -> None:
        """
        ResNet constructor.

        Parameters:
        - block (Type[Union[BasicBlock, Bottleneck]]): The type of block (BasicBlock or Bottleneck) to use in the ResNet model.
        - layers (List[int]): The list of numbers of layers in each block of the ResNet model.
        - num_classes (int): The number of output classes (default is 1).
        - zero_init_residual (bool): If True, zero-initialize the last BN in each residual branch (default is False).
        - groups (int): The number of groups for the ResNet model (default is 1).
        - width_per_group (int): The width of each group for the ResNet model (default is 64).
        - replace_stride_with_dilation (Optional[List[bool]]): If provided, it indicates whether to replace the 2x2 stride with a dilated convolution instead in each stage (default is None).
        - norm_layer (Optional[Callable[..., nn.Module]]): The normalization layer to use in the ResNet model (default is nn.BatchNorm2d).
        - short_cat (bool): If True, use short concatenation (default is False).

        Returns:
        - None
        """
        super(ResNet, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer

        self.inplanes = 64
        self.dilation = 1
        if replace_stride_with_dilation is None:
            # each element in the tuple indicates if we should replace
            # the 2x2 stride with a dilated convolution instead
            replace_stride_with_dilation = [False, False, False]
        if len(replace_stride_with_dilation) != 3:
            raise ValueError("replace_stride_with_dilation should be None "
                             "or a 3-element tuple, got {}".format(replace_stride_with_dilation))
        self.groups = groups
        self.short_cat = short_cat
        self.base_width = width_per_group
        self.conv1 = BcosConv2d(2, self.inplanes, kernel_size=7, stride=2, padding=3) #6
        self.avgpool = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2,
                                       dilate=replace_stride_with_dilation[0])
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2,
                                       dilate=replace_stride_with_dilation[1])
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2,
                                       dilate=replace_stride_with_dilation[2])
        self.fc = BcosConv2d(512 * block.expansion, num_classes)

        self.adap_avg_pool = MyAdaptiveAvgPool2d((1,1))
        self.final = FinalLayer(bias=0, norm=1)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # Zero-initialize the last BN in each residual branch,
        # so that the residual branch starts with zeros, and each residual block behaves like an identity.
        # This improves the model by 0.2~0.3% according to https://arxiv.org/abs/1706.02677
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)  # type: ignore[arg-type]
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)  # type: ignore[arg-type]

    def get_features(self, x):
        """
        Get the features from the ResNet model up to the penultimate layer.

        Parameters:
        - x (Tensor): The input tensor to the ResNet model.

        Returns:
        - features (Tensor): The output tensor containing the features up to the penultimate layer of the ResNet model.
        """
        return self.get_sequential_model()[:-1](x)

    def _make_layer(self, block: Type[Union[BasicBlock, Bottleneck]], planes: int, blocks: int,
                    stride: int = 1, dilate: bool = False) -> nn.Sequential:
        """
        Create a sequence of blocks (a layer) for the ResNet model.

        Parameters:
        - block (Type[Union[BasicBlock, Bottleneck]]): The type of block (BasicBlock or Bottleneck) to use in the layer.
        - planes (int): The number of output channels (planes) for the block.
        - blocks (int): The number of blocks in the layer.
        - stride (int): The stride used for the blocks (default is 1).
        - dilate (bool): If True, apply dilation to the blocks (default is False).

        Returns:
        - layer (nn.Sequential): The constructed layer of blocks.
        """
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation
        if dilate:
            self.dilation *= stride
            stride = 1
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, self.groups,
                            self.base_width, previous_dilation, norm_layer, self.short_cat))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, groups=self.groups,
                                base_width=self.base_width, dilation=self.dilation,
                                norm_layer=norm_layer))

        return nn.Sequential(*layers)

    def get_sequential_model(self):
        """
        Get the ResNet model as a nn.Sequential.

        Returns:
        - model (nn.Sequential): The ResNet model as a sequential container.
        """
        model = nn.Sequential(
            self.conv1,
            self.avgpool,
            *[m for m in self.layer1],
            *[m for m in self.layer2],
            *[m for m in self.layer3],
            *[m for m in self.layer4],
            self.fc
        )
        return model

    def get_layer_idx(self, idx):
        """
        Get the index of a layer in the ResNet model based on the input index.

        Parameters:
        - idx (int): The input index.

        Returns:
        - layer_idx (int): The index of the layer in the ResNet model.
        """
        return int(np.ceil(len(self.get_sequential_model())*idx/10))

    def _forward_impl(self, x: Tensor) -> Tensor:
        """
        Implementation of the forward pass for the model.

        Parameters:
        - x (Tensor): The input tensor to the model.

        Returns:
        - output (Tensor): The output tensor from the model.
        """
        # See note [TorchScript super()]
        x = self.conv1(x)
        x = self.avgpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.fc(x)
        x = self.adap_avg_pool(x)
        x = self.final(x)
        return x

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass of the model.

        Parameters:
        - x (Tensor): The input tensor to the model.

        Returns:
        - output (Tensor): The output tensor from the model.
        """
        return self._forward_impl(x)


def _resnet(
    arch: str,
    block: Type[Union[BasicBlock, Bottleneck]],
    layers: List[int],
    pretrained: bool,
    progress: bool,
    **kwargs: Any
) -> ResNet:
    """
    Constructs a ResNet model architecture.

    Parameters:
    - arch (str): The architecture type of the ResNet model.
    - block (Type[Union[BasicBlock, Bottleneck]]): The type of basic block to use for the ResNet model.
    - layers (List[int]): The list of numbers of layers in each block of the ResNet model.
    - pretrained (bool): If True, loads the pretrained weights for the ResNet model.
    - progress (bool): If True, displays a progress bar when loading the pretrained weights.
    - **kwargs (Any): Other optional keyword arguments for the ResNet model.

    Returns:
    - model (ResNet): The constructed ResNet model.
    """
    model = ResNet(block, layers, **kwargs)
    return model


def bcos_resnet50(pretrained: bool = False, progress: bool = False, **kwargs: Any) -> ResNet:
    r"""ResNet-50 model from
    `"Deep Residual Learning for Image Recognition" <https://arxiv.org/pdf/1512.03385.pdf>`_.
    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return _resnet('resnet50', Bottleneck, [3, 4, 6, 3], pretrained, progress,
                   **kwargs)


def bcos_resnet18(pretrained: bool = False, progress: bool = False, **kwargs: Any) -> ResNet:
    r"""ResNet-18 model from
    `"Deep Residual Learning for Image Recognition" <https://arxiv.org/pdf/1512.03385.pdf>`_.
    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    return _resnet('resnet18', BasicBlock, [2, 2, 2, 2], pretrained, progress,
                   **kwargs)
