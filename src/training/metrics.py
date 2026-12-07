import torch
import torch.nn.functional as F
from torchmetrics.functional.classification import (
    binary_auroc,
    binary_average_precision,
)

IGNORE_INDEX = -1


def flatten_valid(probs, targets):
    probs = probs.reshape(-1)
    targets = targets.reshape(-1)
    valid = targets != IGNORE_INDEX
    return probs[valid], targets[valid]


def _degenerate(targets):
    t = targets.reshape(-1)
    t = t[t != IGNORE_INDEX]
    return t.numel() == 0 or t.max() == t.min()


def confusion_counts(preds, targets):
    tp = int((preds.eq(1) & targets.eq(1)).sum())
    fp = int((preds.eq(1) & targets.eq(0)).sum())
    fn = int((preds.eq(0) & targets.eq(1)).sum())
    tn = int((preds.eq(0) & targets.eq(0)).sum())
    return tp, fp, fn, tn


def basic_metrics(probs, targets, threshold=0.5):
    p, t = flatten_valid(probs, targets)
    preds = (p >= threshold).long()
    t = t.long()
    tp, fp, fn, tn = confusion_counts(preds, t)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    accuracy = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) > 0 else 0.0
    bias = (tp + fp) / (tp + fn) if (tp + fn) > 0 else float("nan")

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "bias": bias,
    }


def average_precision(probs, targets):
    target = targets.long()
    if _degenerate(target):
        return float("nan")
    return float(binary_average_precision(probs, target, ignore_index=IGNORE_INDEX).item())


def auroc(probs, targets):
    target = targets.long()
    if _degenerate(target):
        return float("nan")
    return float(binary_auroc(probs, target, ignore_index=IGNORE_INDEX).item())


def _box_filter(x, w):
    return F.avg_pool2d(x, kernel_size=w, stride=1, padding=w // 2, count_include_pad=True)


def fss(probs, targets, threshold, windows=(3, 5, 9, 15)):
    preds = (probs >= threshold).float()
    targ = torch.where(targets == IGNORE_INDEX, torch.zeros_like(targets), targets).float()

    out = {}
    for w in windows:
        pf = _box_filter(preds, w)
        tf = _box_filter(targ, w)
        denom = (pf ** 2).mean(dim=(1, 2, 3)) + (tf ** 2).mean(dim=(1, 2, 3))
        valid = denom >= 1e-8
        if valid.sum() == 0:
            out[w] = float("nan")
            continue
        score = 1.0 - ((pf - tf) ** 2).mean(dim=(1, 2, 3))[valid] / denom[valid]
        out[w] = float(score.mean().item())
    return out


def average_surface_distance(probs, targets, threshold=0.5):
    preds = probs >= threshold
    targ = torch.where(targets == IGNORE_INDEX, torch.zeros_like(targets), targets).bool()

    distances = []
    excluded = 0
    n = preds.shape[0]
    for i in range(n):
        p_mask, t_mask = preds[i, 0], targ[i, 0]
        if p_mask.sum() == 0 or t_mask.sum() == 0:
            excluded += 1
            continue
        p_coords = torch.nonzero(p_mask).float()
        t_coords = torch.nonzero(t_mask).float()
        d = torch.cdist(p_coords, t_coords)
        distances.append(0.5 * (d.min(dim=1).values.mean() + d.min(dim=0).values.mean()))

    asd = float(torch.stack(distances).mean().item()) if distances else float("nan")
    excluded_fraction = excluded / n if n > 0 else float("nan")
    return asd, excluded_fraction


def compute_epoch_metrics(probs, targets, threshold=0.5):
    m = basic_metrics(probs, targets, threshold)
    return {"f1": m["f1"], "iou": m["iou"]}


def compute_full_metrics(probs, targets, threshold=0.5):
    m = basic_metrics(probs, targets, threshold)
    m["ap"] = average_precision(probs, targets)
    m["auroc"] = auroc(probs, targets)
    m["asd"], m["asd_excluded_fraction"] = average_surface_distance(probs, targets, threshold)
    for w, score in fss(probs, targets, threshold).items():
        m[f"fss_w{w}"] = score
    return m
