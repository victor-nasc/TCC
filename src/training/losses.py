import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import config


class CombinedLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.pos_weight = config.POS_WEIGHT
        self.bce_weight = config.BCE_WEIGHT
        self.dice_weight = config.DICE_WEIGHT
        self.smooth = 1.0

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
