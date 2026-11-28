"""自建卷积网络与两种输入尺寸的 ResNet-18。"""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, ResNet50_Weights, resnet18, resnet50


class BlurPool(nn.Module):
    def __init__(self, channels):
        super().__init__()
        step = torch.tensor([1.0, 2.0, 1.0])
        kernel = (step[:, None] * step[None, :]) / 16
        self.register_buffer("kernel", kernel.expand(channels, 1, 3, 3).contiguous())

    def forward(self, x):
        # 降采样前在相邻位置做固定加权平均。
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
        return F.conv2d(padded, self.kernel, stride=2, groups=x.shape[1])


class SmallCNN(nn.Module):
    def __init__(self, dropout=0.0, blur_first=False):
        super().__init__()
        stages = []
        incoming = 3
        for channels in (64, 128, 256):
            pool = nn.MaxPool2d(2)
            if blur_first and not stages:
                pool = nn.Sequential(nn.MaxPool2d(2, stride=1), BlurPool(channels))
            stages.append(nn.Sequential(
                nn.Conv2d(incoming, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
                pool,
            ))
            incoming = channels
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(256, 10)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        x = self.stages(x)
        x = self.pool(x).flatten(1)
        return self.fc(self.dropout(x))


def make_model(arch, pretrained=False, dropout=0.0):
    if arch in ("cnn", "cnn_blur"):
        if pretrained:
            raise ValueError("自建网络从头训练")
        return SmallCNN(dropout, blur_first=arch == "cnn_blur")
    if arch == "resnet50":
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 10)
        return model
    if arch not in ("resnet32", "resnet"):
        raise ValueError(f"未知架构 {arch}")
    if arch == "resnet32" and pretrained:
        raise ValueError("小图残差版替换了首层，和预训练参照分开")
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    if arch == "resnet32":
        model.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        nn.init.kaiming_normal_(model.conv1.weight, mode="fan_out", nonlinearity="relu")
        model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, 10)
    return model
