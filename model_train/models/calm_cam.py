import torch
import torch.nn.functional as F
import torch.nn as nn


def add_subclass_maps(cams, labels, superclass, mean=False, minmax=False):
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
        self.attribution_method = attribution_method

        self.conv_last = None
        self.attention = None

    def set_layers(self, conv_last, attention):
        self.conv_last = conv_last
        self.attention = attention

    def get_cam(self, f, f_former, labels,
                superclass=None, return_cam='vanilla'):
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
        """ p(y|x) """
        if 'CALM' in self.attribution_method:
            joint_likelihood = self._joint_likelihood(f, f_former)
            likelihood = joint_likelihood.sum(dim=[2, 3], keepdim=True)
            likelihood = likelihood.log() if is_log else likelihood
        elif self.attribution_method == 'CAM':
            f = F.adaptive_avg_pool2d(f, (1, 1))
            likelihood = F.log_softmax(f, dim=1) if is_log \
                         else F.softmax(f, dim=1)
        else:
            raise ValueError('Invalid attribution_method argument: '
                             f'{self.attribution_method}')
        return likelihood, f

    def _latent_prior(self, f, f_former, is_log=False):
        """ p(z|x) """
        z = self.attention(f_former)
        batch_size, _, height, width = z.size()
        z = z / z.sum(dim=[2, 3], keepdim=True).detach()
        if is_log:
            z[z < 1e-8] += 1e-8
            z = z.log()
        return z

    def _latent_posterior(self, f, f_former):
        """ p(z|x,y) """
        numerator = self._joint_likelihood(f, f_former)
        denominator, _ = self._likelihood(f, f_former)
        latent_posterior = numerator / (denominator + 1e-10)
        return latent_posterior

    def _conditional_likelihood(self, f, is_log=False):
        """ p(y|x,z) """
        conditional_likelihood = F.log_softmax(f, dim=1) if is_log \
            else F.softmax(f, dim=1)
        return conditional_likelihood

    def _joint_likelihood(self, f, f_former, is_log=False):
        """  p(y,z|x) """
        conditional_likelihood = self._conditional_likelihood(f, is_log)
        latent_prior = self._latent_prior(None, f_former, is_log)
        joint_likelihood = conditional_likelihood + latent_prior \
            if is_log else \
            conditional_likelihood * latent_prior
        return joint_likelihood

def initialize_weights(modules, init_mode):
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
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None,
                 base_width=64):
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

        initialize_weights(self.modules(), init_mode='xavier')
        self.process.set_layers(self.conv_last, self.attention)

    def forward(self, x, labels=None, superclass=None, return_cam=False):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        f_former = self.layer4(x)
        f = self.conv_last(f_former)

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
        layers = self._layer(block, planes, blocks, stride)
        return nn.Sequential(*layers)

    def _layer(self, block, planes, blocks, stride):
        downsample = get_downsampling_layer(
            self.inplanes, block, planes, stride)

        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return layers

    def _get_attention(self):
        return nn.Sequential(
                nn.Conv2d(512 * self.block.expansion, 1, kernel_size=1),
                nn.ReLU(inplace=True),
        )


def get_downsampling_layer(inplanes, block, planes, stride):
    outplanes = planes * block.expansion
    if stride == 1 and inplanes == outplanes:
        return
    else:
        return nn.Sequential(
            nn.Conv2d(inplanes, outplanes, 1, stride, bias=False),
            nn.BatchNorm2d(outplanes),
        )

def calm_resnet50(pretrained=False, pretrained_path=None, **kwargs):
    model = ResNet(Bottleneck, [3, 4, 6, 3], **kwargs)
    return model