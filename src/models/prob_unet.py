import torch
import torch.distributions as D
import torch.nn as nn

from src import config
from src.models.backbone import BackboneDecoder, BackboneEncoder


class AxisAlignedConvGaussian(nn.Module):

    def __init__(self, in_channels, latent_dim):
        super().__init__()
        self.encoder = BackboneEncoder(in_channels)
        self.proj = nn.Conv2d(self.encoder.out_channels, latent_dim * 2, 1)

    def forward(self, x):
        h, _ = self.encoder(x)
        h = h.mean(dim=(2, 3), keepdim=True)
        mu, log_sigma = self.proj(h).squeeze(-1).squeeze(-1).chunk(2, dim=1)
        return D.Normal(mu, torch.exp(log_sigma.clamp(min=-10, max=10)))


class FComb(nn.Module):

    def __init__(self, feature_channels, latent_dim, out_channels, depth=3):
        super().__init__()
        layers = []
        in_ch = feature_channels + latent_dim
        for _ in range(depth - 1):
            layers += [nn.Conv2d(in_ch, feature_channels, 1), nn.SiLU()]
            in_ch = feature_channels
        layers.append(nn.Conv2d(in_ch, out_channels, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, features, z):
        B, _, H, W = features.shape
        z = z.view(B, -1, 1, 1).expand(-1, -1, H, W)
        return self.net(torch.cat([features, z], dim=1))


class ProbUNet(nn.Module):
    def __init__(self, in_channels=12, out_channels=1):
        super().__init__()
        self.out_channels = out_channels
        self.latent_dim = config.LATENT_DIM
        self.test_samples = config.TEST_SAMPLES
        self.val_samples = config.VAL_SAMPLES
        self.kl_weight = config.KL_WEIGHT
        base = config.BASE_CHANNELS

        self.unet_encoder = BackboneEncoder(in_channels)
        self.unet_decoder = BackboneDecoder(self.unet_encoder.out_channels, base)
        self.prior = AxisAlignedConvGaussian(in_channels, self.latent_dim)
        self.posterior = AxisAlignedConvGaussian(in_channels + out_channels, self.latent_dim)
        self.fcomb = FComb(base, self.latent_dim, out_channels, depth=config.FCOMB_DEPTH)

    def _features(self, images):
        h, skips = self.unet_encoder(images)
        return self.unet_decoder(h, skips)

    def training_step(self, images, masks, criterion):
        features = self._features(images)
        prior_dist = self.prior(images)
        posterior_dist = self.posterior(torch.cat([images, masks.clamp(min=0)], dim=1))

        z_post = posterior_dist.rsample()
        recon_logits = self.fcomb(features, z_post)
        recon_loss, components = criterion(recon_logits, masks)
        components = dict(components)

        kl = D.kl_divergence(posterior_dist, prior_dist).sum(dim=1).mean()
        total = recon_loss + self.kl_weight * kl
        components["kl"] = kl.item()

        with torch.no_grad():
            probs = torch.sigmoid(self.fcomb(features, prior_dist.sample()))

        return total, components, probs

    @torch.no_grad()
    def forward(self, images):
        features = self._features(images)
        prior_dist = self.prior(images)
        probs = 0.0
        for _ in range(self.val_samples):
            probs = probs + torch.sigmoid(self.fcomb(features, prior_dist.sample()))
        probs = probs / self.val_samples
        return torch.logit(probs.clamp(1e-6, 1 - 1e-6))

    @torch.no_grad()
    def sample_probs(self, images):
        features = self._features(images)
        prior_dist = self.prior(images)
        samples = [torch.sigmoid(self.fcomb(features, prior_dist.sample())) for _ in range(self.test_samples)]
        return torch.stack(samples, dim=0)
