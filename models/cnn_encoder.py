import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class CNNEncoder(nn.Module):
    """Extract global or spatial features, with optional layer4 fine-tuning."""

    def __init__(self, weights: ResNet18_Weights | None = ResNet18_Weights.DEFAULT,
                 spatial: bool = False, fine_tune_layer4: bool = False):
        super().__init__()
        self.backbone = resnet18(weights=weights)
        self.feature_size = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.backbone.requires_grad_(False)
        self.backbone.layer4.requires_grad_(fine_tune_layer4)
        self.spatial = spatial

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # Keep batch-normalization statistics fixed while layer4 weights can learn.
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
