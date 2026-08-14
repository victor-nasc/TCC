"""CombinedLoss: BCE (with POS_WEIGHT) + soft Dice, both restricted to
non-uncertain pixels -- targets are {-1, 0, 1} with -1 excluded from loss
and every metric unless data.uncertain_as_background folds it into 0."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import config


class CombinedLoss(nn.Module):
    def __init__(self, pos_weight=None, bce_weight=None, dice_weight=None, smooth=1.0):
        super().__init__()
        self.pos_weight = pos_weight if pos_weight is not None else config.POS_WEIGHT
        self.bce_weight = bce_weight if bce_weight is not None else config.BCE_WEIGHT
        self.dice_weight = dice_weight if dice_weight is not None else config.DICE_WEIGHT
        self.smooth = smooth

    def forward(self, logits, targets):
        valid = (targets != -1).float()
        targets_clamped = targets.clamp(min=0)

        pos_weight = torch.tensor(self.pos_weight, device=logits.device, dtype=logits.dtype)
        bce = F.binary_cross_entropy_with_logits(
            logits, targets_clamped, pos_weight=pos_weight, reduction="none")
        bce = (bce * valid).sum() / valid.sum().clamp(min=1.0)

        probs = torch.sigmoid(logits) * valid
        targets_valid = targets_clamped * valid
        intersection = (probs * targets_valid).sum(dim=(1, 2, 3))
        union = probs.sum(dim=(1, 2, 3)) + targets_valid.sum(dim=(1, 2, 3))
        dice = 1.0 - ((2 * intersection + self.smooth) / (union + self.smooth))
        dice = dice.mean()

        total = self.bce_weight * bce + self.dice_weight * dice
        return total, {"bce": bce.item(), "dice": dice.item()}
