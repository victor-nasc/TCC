import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src import config
from src.models.backbone import BackboneDecoder, BackboneEncoder


class SSN(nn.Module):
    def __init__(self, in_channels=12, out_channels=1):
        super().__init__()
        self.out_channels = out_channels
        self.epsilon = config.EPSILON
        self.mc_samples = config.MC_SAMPLES
        self.test_samples = config.TEST_SAMPLES
        self.rank = config.RANK
        base = config.BASE_CHANNELS

        self.encoder = BackboneEncoder(in_channels)
        self.decoder = BackboneDecoder(self.encoder.out_channels, base)
        self.mean_head = nn.Conv2d(base, out_channels, 1)
        self.log_diag_head = nn.Conv2d(base, out_channels, 1)
        self.rank_head = nn.Conv2d(base, out_channels * self.rank, 1)

    def _params(self, images):
        h, skips = self.encoder(images)
        features = self.decoder(h, skips)
        mean = self.mean_head(features)
        log_diag = self.log_diag_head(features)
        B, _, H, W = mean.shape
        factor = self.rank_head(features).view(B, self.rank, self.out_channels, H, W)
        return mean, log_diag, factor

    def _sample(self, mean, log_diag, factor, num_samples):
        B, C, H, W = mean.shape
        std = (torch.exp(log_diag) + self.epsilon).sqrt()
        eps_diag = torch.randn(num_samples, B, C, H, W, device=mean.device, dtype=mean.dtype)
        eps_rank = torch.randn(num_samples, B, self.rank, device=mean.device, dtype=mean.dtype)
        diag_term = std.unsqueeze(0) * eps_diag
        rank_term = torch.einsum("sbr,brchw->sbchw", eps_rank, factor)
        return mean.unsqueeze(0) + diag_term + rank_term

    def training_step(self, images, masks, criterion):
        mean, log_diag, factor = self._params(images)
        valid = (masks != -1).float()
        targets = masks.clamp(min=0)

        samples = self._sample(mean, log_diag, factor, self.mc_samples)
        S = samples.shape[0]
        pos_weight = torch.tensor(config.POS_WEIGHT, device=images.device, dtype=images.dtype)
        per_pixel_bce = F.binary_cross_entropy_with_logits(
            samples, targets.unsqueeze(0).expand_as(samples), pos_weight=pos_weight, reduction="none")
        n_valid = valid.sum(dim=(1, 2, 3)).clamp(min=1.0)
        per_sample_loss = (per_pixel_bce * valid.unsqueeze(0)).sum(dim=(2, 3, 4)) / n_valid.unsqueeze(0)
        per_image_nll = -(torch.logsumexp(-per_sample_loss, dim=0) - math.log(S))
        nll_loss = per_image_nll.mean()
        loss = nll_loss

        with torch.no_grad():
            _, components = criterion(mean, masks)
            probs = torch.sigmoid(mean)
        components = dict(components)
        components["nll"] = nll_loss.item()

        return loss, components, probs

    @torch.no_grad()
    def forward(self, images):
        mean, _, _ = self._params(images)
        return mean

    @torch.no_grad()
    def sample_probs(self, images):
        mean, log_diag, factor = self._params(images)
        samples = self._sample(mean, log_diag, factor, self.test_samples)
        return torch.sigmoid(samples)
