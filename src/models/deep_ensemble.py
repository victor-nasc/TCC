import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from src import config
from src.models.backbone import Backbone


class DeepEnsemble(nn.Module):
    def __init__(self, in_channels=12, out_channels=1):
        super().__init__()
        self.num_members = config.NUM_MEMBERS
        self.members = nn.ModuleList([Backbone(in_channels, out_channels) for _ in range(self.num_members)])

    def training_step(self, images, masks, criterion):
        total_loss = 0.0
        summed_components = {}
        summed_probs = 0.0
        for member in self.members:
            logits = checkpoint(member, images, use_reentrant=False)
            loss, components = criterion(logits, masks)
            total_loss = total_loss + loss
            for key, value in components.items():
                summed_components[key] = summed_components.get(key, 0.0) + value
            summed_probs = summed_probs + torch.sigmoid(logits.detach())

        loss = total_loss / self.num_members
        avg_components = {key: value / self.num_members for key, value in summed_components.items()}
        probs = summed_probs / self.num_members
        return loss, avg_components, probs

    @torch.no_grad()
    def forward(self, images):
        probs = 0.0
        for member in self.members:
            probs = probs + torch.sigmoid(member(images))
        probs = probs / self.num_members
        return torch.logit(probs.clamp(1e-6, 1 - 1e-6))

    @torch.no_grad()
    def sample_probs(self, images):
        samples = [torch.sigmoid(member(images)) for member in self.members]
        return torch.stack(samples, dim=0)
