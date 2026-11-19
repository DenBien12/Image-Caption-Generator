import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class CNNEncoder(nn.Module):
    """Extract one 512-dimensional ResNet-18 feature vector per image."""

    def __init__(self, weights: ResNet18_Weights | None = ResNet18_Weights.DEFAULT):
        super().__init__()
        self.backbone = resnet18(weights=weights)
        self.feature_size = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.backbone.requires_grad_(False)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        self.backbone.eval()
        return self.backbone(images)
