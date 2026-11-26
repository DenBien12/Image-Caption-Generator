import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class CNNEncoder(nn.Module):
    """Extract one 512-dimensional ResNet-18 feature vector per image."""

    def __init__(self, weights: ResNet18_Weights | None = ResNet18_Weights.DEFAULT,
                 spatial: bool = False):
        super().__init__()
        self.backbone = resnet18(weights=weights)
        self.feature_size = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.backbone.requires_grad_(False)
        self.spatial = spatial

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        self.backbone.eval()
        if self.spatial:
            features = self.backbone.maxpool(self.backbone.relu(
                self.backbone.bn1(self.backbone.conv1(images))))
            features = self.backbone.layer1(features)
            features = self.backbone.layer2(features)
            features = self.backbone.layer3(features)
            features = self.backbone.layer4(features)
            return features.flatten(2).transpose(1, 2)
        return self.backbone(images)
