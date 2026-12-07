import torch
import torch.nn as nn

from src.models.backbone import Backbone


class DeterministicBackbone(nn.Module):
    def __init__(self, in_channels=12, out_channels=1):
        super().__init__()
        self.backbone = Backbone(in_channels, out_channels)

    def training_step(self, images, masks, criterion):
        logits = self.backbone(images)
        loss, components = criterion(logits, masks)
        return loss, components, torch.sigmoid(logits.detach())

    def forward(self, images):
        return self.backbone(images)
