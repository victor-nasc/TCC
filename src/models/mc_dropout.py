import torch
import torch.nn as nn

from src import config
from src.models.backbone import Backbone


class MCDropout(nn.Module):
    def __init__(self, in_channels=12, out_channels=1):
        super().__init__()
        self.backbone = Backbone(in_channels, out_channels)
        self.test_samples = config.TEST_SAMPLES
        self.val_samples = config.VAL_SAMPLES

    def _enable_dropout(self):
        for m in self.backbone.modules():
            if isinstance(m, nn.Dropout2d):
                m.train()

    def training_step(self, images, masks, criterion):
        logits = self.backbone(images)
        loss, components = criterion(logits, masks)
        probs = torch.sigmoid(logits.detach())
        return loss, components, probs

    @torch.no_grad()
    def forward(self, images):
        self._enable_dropout()
        probs = 0.0
        for _ in range(self.val_samples):
            probs = probs + torch.sigmoid(self.backbone(images))
        probs = probs / self.val_samples
        return torch.logit(probs.clamp(1e-6, 1 - 1e-6))

    @torch.no_grad()
    def sample_probs(self, images):
        self._enable_dropout()
        samples = [torch.sigmoid(self.backbone(images)) for _ in range(self.test_samples)]
        return torch.stack(samples, dim=0)
