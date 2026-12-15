import torch
import torch.nn as nn
from collections import OrderedDict


class AMFE(nn.Module):
    """Adaptive Multi-scale Feature Enhancement module used in the experiments."""

    def __init__(self, channels: int = 256):
        super().__init__()
        self.local_branch = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1,
            groups=channels, bias=False
        )
        self.context_branch = nn.Conv2d(
            channels, channels, kernel_size=3, padding=2,
            dilation=2, groups=channels, bias=False
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.gamma = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        local_features = self.local_branch(x)
        context_features = self.context_branch(x)
        combined = torch.cat((local_features, context_features), dim=1)
        enhanced = self.fusion(combined)
        return x + self.gamma * enhanced


class AMFEBackbone(nn.Module):
    """Apply the shared AMFE module to FPN levels '0' and '1' only."""

    def __init__(self, original_backbone: nn.Module, amfe_module: AMFE):
        super().__init__()
        self.original_backbone = original_backbone
        self.amfe = amfe_module
        self.out_channels = original_backbone.out_channels

    def forward(self, images):
        features = self.original_backbone(images)
        enhanced_features = OrderedDict()
        for name, feature in features.items():
            enhanced_features[name] = (
                self.amfe(feature) if name in ("0", "1") else feature
            )
        return enhanced_features
