import torch
import torch.nn as nn
import torch.nn.functional as F

from src import config


class BayesianConv2d(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, rho_init=-5.0):
        super().__init__()
        self.stride = stride
        self.padding = padding
        self.prior_sigma = config.PRIOR_SIGMA

        self.weight_mu = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size, kernel_size))
        self.weight_rho = nn.Parameter(torch.full_like(self.weight_mu, rho_init))
        self.bias_mu = nn.Parameter(torch.zeros(out_channels))
        self.bias_rho = nn.Parameter(torch.full((out_channels,), rho_init))

        nn.init.kaiming_normal_(self.weight_mu, nonlinearity="relu")
        fan_in = in_channels * kernel_size * kernel_size
        bound = 1.0 / (fan_in ** 0.5)
        nn.init.uniform_(self.bias_mu, -bound, bound)

    def forward(self, x):
        weight_sigma = F.softplus(self.weight_rho)
        bias_sigma = F.softplus(self.bias_rho)

        act_mu = F.conv2d(x, self.weight_mu, self.bias_mu, stride=self.stride, padding=self.padding)
        act_var = F.conv2d(x.pow(2), weight_sigma.pow(2), bias_sigma.pow(2),
                            stride=self.stride, padding=self.padding)
        eps = torch.randn_like(act_mu)
        return act_mu + eps * act_var.clamp_min(1e-12).sqrt()

    def kl(self):
        def gaussian_kl(mu, sigma):
            return (torch.log(self.prior_sigma / sigma) +
                    (sigma.pow(2) + mu.pow(2)) / (2 * self.prior_sigma ** 2) - 0.5).sum()
        weight_sigma = F.softplus(self.weight_rho)
        bias_sigma = F.softplus(self.bias_rho)
        return gaussian_kl(self.weight_mu, weight_sigma) + gaussian_kl(self.bias_mu, bias_sigma)


def kl_divergence(module, reduction="mean"):
    layers = [m for m in module.modules() if isinstance(m, BayesianConv2d)]
    total_kl = sum(m.kl() for m in layers)
    if reduction == "sum":
        return total_kl
    n_params = sum(m.weight_mu.numel() + m.bias_mu.numel() for m in layers)
    return total_kl / n_params


class BayesianResidualBlock(nn.Module):

    def __init__(self, in_ch, out_ch, groups=8, dropout=0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, in_ch), in_ch)
        self.conv1 = BayesianConv2d(in_ch, out_ch, 3, padding=1)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.norm2 = nn.GroupNorm(min(groups, out_ch), out_ch)
        self.conv2 = BayesianConv2d(out_ch, out_ch, 3, padding=1)
        self.skip = BayesianConv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.dropout(h)
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class BayesianSelfAttentionBlock(nn.Module):

    def __init__(self, channels, num_heads=4, groups=8):
        super().__init__()
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(min(groups, channels), channels)
        self.qkv = BayesianConv2d(channels, channels * 3, 1)
        self.proj = BayesianConv2d(channels, channels, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).reshape(B, 3, self.num_heads, C // self.num_heads, H * W)
        q, k, v = qkv.unbind(1)
        scale = (C // self.num_heads) ** -0.5
        attn = torch.softmax(torch.einsum("bhdn,bhdm->bhnm", q, k) * scale, dim=-1)
        out = torch.einsum("bhnm,bhdm->bhdn", attn, v).reshape(B, C, H, W)
        return x + self.proj(out)


class BayesianUpsample(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = BayesianConv2d(in_ch, out_ch, 3, padding=1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


class BayesianAdaptiveFusion(nn.Module):

    def __init__(self, channels, groups=8):
        super().__init__()
        self.conv1 = BayesianConv2d(channels * 2, channels, 1)
        self.norm = nn.GroupNorm(min(groups, channels), channels)
        self.conv2 = BayesianConv2d(channels, channels, 1)

    def forward(self, decoder_feat, skip_feat):
        g = torch.sigmoid(self.conv2(F.silu(self.norm(self.conv1(torch.cat([decoder_feat, skip_feat], dim=1))))))
        return decoder_feat + g * skip_feat


class BayesianConcatFusion(nn.Module):

    def __init__(self, channels):
        super().__init__()
        self.proj = BayesianConv2d(channels * 2, channels, 1)

    def forward(self, decoder_feat, skip_feat):
        return self.proj(torch.cat([decoder_feat, skip_feat], dim=1))


class BayesianEncoder(nn.Module):

    def __init__(self, in_channels):
        super().__init__()
        base = config.BASE_CHANNELS
        groups = config.NORM_GROUPS
        dropout = config.DROPOUT
        self.stem = BayesianConv2d(in_channels, base, 3, padding=1)

        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        prev_ch = base
        for m in config.CHANNEL_MULTS:
            ch = base * m
            self.down_blocks.append(BayesianResidualBlock(prev_ch, ch, groups, dropout))
            self.downsamples.append(nn.MaxPool2d(2))
            prev_ch = ch

        self.bottleneck1 = BayesianResidualBlock(prev_ch, prev_ch, groups, dropout)
        self.attn = BayesianSelfAttentionBlock(prev_ch, config.NUM_HEADS_SELFATTN, groups)
        self.bottleneck2 = BayesianResidualBlock(prev_ch, prev_ch, groups, dropout)
        self.out_channels = prev_ch

    def forward(self, x):
        h = self.stem(x)
        skips = []
        for block, down in zip(self.down_blocks, self.downsamples):
            h = block(h)
            skips.append(h)
            h = down(h)

        h = self.bottleneck1(h)
        h = self.attn(h)
        h = self.bottleneck2(h)
        return h, skips


class BayesianDecoder(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()
        base = config.BASE_CHANNELS
        groups = config.NORM_GROUPS
        dropout = config.DROPOUT
        concat = config.SKIP_MODE == "concat"
        chs = [base * m for m in config.CHANNEL_MULTS]

        self.up_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        self.fusions = nn.ModuleList()
        prev_ch = in_channels
        for ch in reversed(chs):
            self.upsamples.append(BayesianUpsample(prev_ch, ch))
            self.fusions.append(BayesianConcatFusion(ch) if concat else BayesianAdaptiveFusion(ch, groups=groups))
            self.up_blocks.append(BayesianResidualBlock(ch, ch, groups, dropout))
            prev_ch = ch

        self.head_norm = nn.GroupNorm(min(groups, prev_ch), prev_ch)
        self.head = BayesianConv2d(prev_ch, out_channels, 3, padding=1)

    def forward(self, h, skips):
        skips = list(skips)
        for up, fuse, block in zip(self.upsamples, self.fusions, self.up_blocks):
            h = up(h)
            h = fuse(h, skips.pop())
            h = block(h)
        return self.head(F.silu(self.head_norm(h)))
