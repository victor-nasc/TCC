import torch
import torch.nn as nn

from src import config
from src.models.bayesian_backbone import BayesianDecoder, BayesianEncoder, kl_divergence


class BNN(nn.Module):
    def __init__(self, in_channels=12, out_channels=1):
        super().__init__()
        self.kl_weight = config.KL_WEIGHT
        self.test_samples = config.TEST_SAMPLES
        self.val_samples = config.VAL_SAMPLES

        self.encoder = BayesianEncoder(in_channels)
        self.decoder = BayesianDecoder(self.encoder.out_channels, out_channels)

    def _logits(self, images):
        h, skips = self.encoder(images)
        return self.decoder(h, skips)

    def training_step(self, images, masks, criterion):
        logits = self._logits(images)
        recon_loss, components = criterion(logits, masks)
        components = dict(components)

        kl = kl_divergence(self, reduction="mean")
        total = recon_loss + self.kl_weight * kl
        components["kl"] = kl.item()

        probs = torch.sigmoid(logits.detach())
        return total, components, probs

    @torch.no_grad()
    def forward(self, images):
        probs = 0.0
        for _ in range(self.val_samples):
            probs = probs + torch.sigmoid(self._logits(images))
        probs = probs / self.val_samples
        return torch.logit(probs.clamp(1e-6, 1 - 1e-6))

    @torch.no_grad()
    def sample_probs(self, images):
        samples = [torch.sigmoid(self._logits(images)) for _ in range(self.test_samples)]
        return torch.stack(samples, dim=0)
