"""Shared residual encoder/decoder backbone reused by the generative UQ
models (FlowMatching now; SSN/Diffusion/ProbUNet planned) so the benchmark
isolates the UQ *mechanism* -- they differ only in the training objective
wrapped around this backbone, not the architecture. DDPM/ADM-style residual
blocks + a self-attention bottleneck, with adaptive skip fusion (ablation
stand-in: ConcatFusion)."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim, max_period=10000):
    """Sinusoidal embedding (Transformer/DDPM convention). t: (B,), continuous
    in [0, 1] -- scaled by 1000 to spread across the same frequency range a
    discretized 1000-step schedule would use."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )
    args = t.float()[:, None] * 1000.0 * freqs[None]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class TimeMLP(nn.Module):
    """Sinusoidal embedding -> 2-layer MLP producing the vector each
    ResidualBlock's FiLM layer conditions on."""

    def __init__(self, dim, hidden=None):
        super().__init__()
        hidden = hidden or dim * 4
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.out_dim = hidden

    def forward(self, t_emb):
        return self.net(t_emb)


class ResidualBlock(nn.Module):
    """ADM/DDPM-style residual block"""

    def __init__(self, in_ch, out_ch, time_dim=None, groups=8, dropout=0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.film = nn.Linear(time_dim, out_ch * 2) if time_dim is not None else None
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.norm2 = nn.GroupNorm(min(groups, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb=None):
        h = self.conv1(F.silu(self.norm1(x)))
        if self.film is not None:
            scale, shift = self.film(t_emb).chunk(2, dim=-1)
            h = h * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.dropout(h)
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)

class SelfAttentionBlock(nn.Module):
    """DDPM/ADM-style self-attention over spatial positions, applied at the
    bottleneck resolution: GroupNorm, QKV via 1x1 convs, scaled dot-product
    attention, output projection, residual."""

    def __init__(self, channels, num_heads=4, groups=8):
        super().__init__()
        assert channels % num_heads == 0
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(min(groups, channels), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).reshape(B, 3, self.num_heads, C // self.num_heads, H * W)
        q, k, v = qkv.unbind(1)
        scale = (C // self.num_heads) ** -0.5
        attn = torch.softmax(torch.einsum("bhdn,bhdm->bhnm", q, k) * scale, dim=-1)
        out = torch.einsum("bhnm,bhdm->bhdn", attn, v).reshape(B, C, H, W)
        return x + self.proj(out)


class Upsample(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


class AdaptiveFusion(nn.Module):
    """Learned per-pixel, per-channel gate over [decoder_feat, skip_feat]
    deciding how much of the encoder skip to admit at each resolution,
    rather than a fixed concatenation."""

    def __init__(self, channels, groups=8):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1),
            nn.GroupNorm(min(groups, channels), channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, decoder_feat, skip_feat):
        g = self.gate(torch.cat([decoder_feat, skip_feat], dim=1))
        return decoder_feat + g * skip_feat


class ConcatFusion(nn.Module):
    """Ablation stand-in for AdaptiveFusion: plain concatenation + 1x1 conv,
    no learned gating."""

    def __init__(self, channels):
        super().__init__()
        self.proj = nn.Conv2d(channels * 2, channels, 1)

    def forward(self, decoder_feat, skip_feat):
        return self.proj(torch.cat([decoder_feat, skip_feat], dim=1))


_FUSIONS = {"adaptive": AdaptiveFusion, "concat": ConcatFusion}


class BackboneEncoder(nn.Module):   
    """Stem + residual downsampling stages + self-attention bottleneck.
    Split out from Backbone so a model can share one trunk across multiple
    differently-headed BackboneDecoders (e.g. FlowMatching's decoupled
    anchor/velocity decoders -- see DualHeadTimeConditionedBackbone in
    flow.py) instead of forcing every objective through the same final
    layers. Returns (bottleneck_features, skips) for a matching
    BackboneDecoder to consume."""

    def __init__(self, in_channels, base_channels=32, channel_mults=(1, 2, 4),
                 time_dim=None, num_heads=4, groups=8, dropout=0.0):
        super().__init__()
        self.stem = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        chs = [base_channels * m for m in channel_mults]
        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        prev_ch = base_channels
        for ch in chs:
            self.down_blocks.append(ResidualBlock(prev_ch, ch, time_dim, groups, dropout))
            self.downsamples.append(nn.MaxPool2d(2))
            prev_ch = ch

        self.bottleneck1 = ResidualBlock(prev_ch, prev_ch, time_dim, groups, dropout)
        self.attn = SelfAttentionBlock(prev_ch, num_heads, groups)
        self.bottleneck2 = ResidualBlock(prev_ch, prev_ch, time_dim, groups, dropout)
        self.out_channels = prev_ch

    def forward(self, x, t_emb=None):
        h = self.stem(x)
        skips = []
        for block, down in zip(self.down_blocks, self.downsamples):
            h = block(h, t_emb)
            skips.append(h)
            h = down(h)

        h = self.bottleneck1(h, t_emb)
        h = self.attn(h)
        h = self.bottleneck2(h, t_emb)
        return h, skips


class BackboneDecoder(nn.Module):
    """Skip-fused residual upsampling stages + output head, paired with a
    BackboneEncoder's (bottleneck_features, skips). `in_channels` must match
    the paired encoder's `out_channels`."""

    def __init__(self, in_channels, out_channels, base_channels=64, channel_mults=(1, 2, 4),
                 time_dim=None, fusion="adaptive", groups=8, dropout=0.2):
        super().__init__()
        fusion_cls = _FUSIONS[fusion]
        chs = [base_channels * m for m in channel_mults]

        self.up_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        self.fusions = nn.ModuleList()
        prev_ch = in_channels
        for ch in reversed(chs):
            self.upsamples.append(Upsample(prev_ch, ch))
            self.fusions.append(fusion_cls(ch))
            self.up_blocks.append(ResidualBlock(ch, ch, time_dim, groups, dropout))
            prev_ch = ch

        self.head_norm = nn.GroupNorm(min(groups, prev_ch), prev_ch)
        self.head = nn.Conv2d(prev_ch, out_channels, 3, padding=1)

    def forward(self, h, skips, t_emb=None):
        skips = list(skips)
        for up, fuse, block in zip(self.upsamples, self.fusions, self.up_blocks):
            h = up(h)
            h = fuse(h, skips.pop())
            h = block(h, t_emb)
        return self.head(F.silu(self.head_norm(h)))


class Backbone(nn.Module):
    """Residual U-Net-style encoder/decoder with a self-attention bottleneck
    and adaptive skip fusion: a single BackboneEncoder + BackboneDecoder
    pair. `time_dim` is None for a plain (untimed) backbone, or an embedding
    size to FiLM-condition every residual block on -- TimeConditionedBackbone
    (flow.py) is the time-conditioned variant reused verbatim by every
    generative UQ model."""

    def __init__(
        self,
        in_channels,
        out_channels,
        base_channels=64,
        channel_mults=(1, 2, 4),
        time_dim=None,
        fusion="adaptive",
        num_heads=4,
        groups=8,
        dropout=0.0,
    ):
        super().__init__()
        self.encoder = BackboneEncoder(in_channels, base_channels, channel_mults,
                                        time_dim, num_heads, groups, dropout)
        self.decoder = BackboneDecoder(self.encoder.out_channels, out_channels, base_channels,
                                        channel_mults, time_dim, fusion, groups, dropout)

    def forward(self, x, t_emb=None):
        h, skips = self.encoder(x, t_emb)
        return self.decoder(h, skips, t_emb)
