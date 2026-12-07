import math

import torch
import torch.nn as nn

from src import config
from src.models.backbone import Backbone


class SWAG(nn.Module):
    def __init__(self, in_channels=12, out_channels=1):
        super().__init__()
        self.backbone = Backbone(in_channels, out_channels)

        self.warmup_epochs = config.WARMUP_EPOCHS
        self.swa_freq = config.SWA_FREQ
        self.max_rank = config.MAX_RANK
        self.test_samples = config.TEST_SAMPLES

        self._param_names, shapes, numels = [], [], []
        for name, p in self.backbone.named_parameters():
            self._param_names.append(name)
            shapes.append(p.shape)
            numels.append(p.numel())
        self._param_shapes = shapes
        self._param_numels = numels
        n_params = sum(numels)

        self.register_buffer("swa_mean", torch.zeros(n_params))
        self.register_buffer("swa_sq_mean", torch.zeros(n_params))
        self.register_buffer("swa_dev", torch.zeros(self.max_rank, n_params))
        self.register_buffer("n_models", torch.zeros((), dtype=torch.long))
        self.register_buffer("dev_ptr", torch.zeros((), dtype=torch.long))
        self.register_buffer("dev_count", torch.zeros((), dtype=torch.long))

    def _flatten_params(self):
        return torch.cat([p.detach().reshape(-1) for p in self.backbone.parameters()])

    def _unflatten(self, flat):
        state, offset = {}, 0
        for name, shape, numel in zip(self._param_names, self._param_shapes, self._param_numels):
            state[name] = flat[offset:offset + numel].view(shape)
            offset += numel
        return state

    @torch.no_grad()
    def _collect(self):
        theta = self._flatten_params()
        n = self.n_models.item()
        self.swa_mean.mul_(n / (n + 1)).add_(theta, alpha=1.0 / (n + 1))
        self.swa_sq_mean.mul_(n / (n + 1)).add_(theta.pow(2), alpha=1.0 / (n + 1))

        deviation = theta - self.swa_mean
        ptr = int(self.dev_ptr.item()) % self.max_rank
        self.swa_dev[ptr].copy_(deviation)

        self.dev_ptr.add_(1)
        self.dev_count.copy_(torch.clamp(self.dev_count + 1, max=self.max_rank))
        self.n_models.add_(1)

    def set_epoch(self, epoch):
        if epoch > self.warmup_epochs and (epoch - self.warmup_epochs - 1) % self.swa_freq == 0:
            self._collect()

    def training_step(self, images, masks, criterion):
        logits = self.backbone(images)
        loss, components = criterion(logits, masks)
        probs = torch.sigmoid(logits.detach())
        return loss, components, probs

    @torch.no_grad()
    def forward(self, images):
        if self.n_models.item() == 0:
            return self.backbone(images)
        return torch.func.functional_call(self.backbone, self._unflatten(self.swa_mean), (images,))

    @torch.no_grad()
    def sample_probs(self, images):
        if self.n_models.item() == 0:
            probs = torch.sigmoid(self.backbone(images))
            return probs.unsqueeze(0).expand(self.test_samples, *probs.shape).contiguous()

        K = int(self.dev_count.item())
        diag_var = (self.swa_sq_mean - self.swa_mean.pow(2)).clamp(min=1e-30)

        samples = []
        for _ in range(self.test_samples):
            theta = self.swa_mean + diag_var.sqrt() * torch.randn_like(self.swa_mean) / math.sqrt(2.0)
            if K > 1:
                z = torch.randn(K, device=self.swa_mean.device, dtype=self.swa_mean.dtype)
                theta = theta + (self.swa_dev[:K].t() @ z) / math.sqrt(2.0 * (K - 1))
            logits = torch.func.functional_call(self.backbone, self._unflatten(theta), (images,))
            samples.append(torch.sigmoid(logits))
        return torch.stack(samples, dim=0)
