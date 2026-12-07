import torch
import torch.nn as nn
import torch.nn.functional as F

from src import config


class ResidualBlock(nn.Module):

    def __init__(self, in_ch, out_ch, groups=8, dropout=0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.norm2 = nn.GroupNorm(min(groups, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.dropout(h)
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)

class SelfAttentionBlock(nn.Module):

    def __init__(self, channels, num_heads=4, groups=8):
        super().__init__()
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

    def __init__(self, channels):
        super().__init__()
        self.proj = nn.Conv2d(channels * 2, channels, 1)

    def forward(self, decoder_feat, skip_feat):
        return self.proj(torch.cat([decoder_feat, skip_feat], dim=1))


_FUSIONS = {"adaptive": AdaptiveFusion, "concat": ConcatFusion}


class BackboneEncoder(nn.Module):

    def __init__(self, in_channels):
        super().__init__()
        base = config.BASE_CHANNELS
        groups = config.NORM_GROUPS
        dropout = config.DROPOUT
        self.stem = nn.Conv2d(in_channels, base, 3, padding=1)

        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        prev_ch = base
        for m in config.CHANNEL_MULTS:
            ch = base * m
            self.down_blocks.append(ResidualBlock(prev_ch, ch, groups, dropout))
            self.downsamples.append(nn.MaxPool2d(2))
            prev_ch = ch

        self.bottleneck1 = ResidualBlock(prev_ch, prev_ch, groups, dropout)
        self.attn = SelfAttentionBlock(prev_ch, config.NUM_HEADS_SELFATTN, groups) if config.ATTENTION else nn.Identity()
        self.bottleneck2 = ResidualBlock(prev_ch, prev_ch, groups, dropout)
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


class BackboneDecoder(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()
        base = config.BASE_CHANNELS
        groups = config.NORM_GROUPS
        dropout = config.DROPOUT
        fusion_cls = _FUSIONS[config.SKIP_MODE]
        chs = [base * m for m in config.CHANNEL_MULTS]

        self.up_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        self.fusions = nn.ModuleList()
        prev_ch = in_channels
        for ch in reversed(chs):
            self.upsamples.append(Upsample(prev_ch, ch))
            self.fusions.append(fusion_cls(ch))
            self.up_blocks.append(ResidualBlock(ch, ch, groups, dropout))
            prev_ch = ch

        self.head_norm = nn.GroupNorm(min(groups, prev_ch), prev_ch)
        self.head = nn.Conv2d(prev_ch, out_channels, 3, padding=1)

    def forward(self, h, skips):
        skips = list(skips)
        for up, fuse, block in zip(self.upsamples, self.fusions, self.up_blocks):
            h = up(h)
            h = fuse(h, skips.pop())
            h = block(h)
        return self.head(F.silu(self.head_norm(h)))


class Backbone(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.encoder = BackboneEncoder(in_channels)
        self.decoder = BackboneDecoder(self.encoder.out_channels, out_channels)

    def forward(self, x):
        h, skips = self.encoder(x)
        return self.decoder(h, skips)
