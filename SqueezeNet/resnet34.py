from torch import nn
import torch

# Minimal BasicBlock to make ResNet instantiation work without external dependencies
class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(planes)
        self.relu  = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out = self.relu(out + identity)
        return out

# https://www.digitalocean.com/community/tutorials/writing-resnet-from-scratch-in-pytorch
class ResNet(nn.Module):
    def __init__(self, block, layers, n_classes):
        super(ResNet, self).__init__()
        self.inplanes = 64
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU())
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer0 = self._make_layer(block, 64, layers[0], stride=1)
        self.layer1 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer2 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer3 = self._make_layer(block, 512, layers[3], stride=2)
        # CHANGE: make pooling size-agnostic
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * getattr(block, "expansion", 1), n_classes)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * getattr(block, "expansion", 1):
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * getattr(block, "expansion", 1), kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * getattr(block, "expansion", 1)),
            )
        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * getattr(block, "expansion", 1)
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

    # NEW: minimal embedding extractor for verification
    @torch.no_grad()
    def extract_embedding(self, x):
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        emb = torch.flatten(x, 1)
        return emb

def build_model(n_classes, image_size=None, gaze=False, depth=34, **kw):
    depth_map = {
        18: [2, 2, 2, 2],
        34: [3, 4, 6, 3],
    }
    layers = depth_map.get(depth, depth_map[34])
    return ResNet(BasicBlock, layers, n_classes)

MODEL = ResNet