import torch

from src import config
from src.data.data import DATA_STATS


def _augmentations():
    return [(k, flip) for flip in (False, True) for k in range(4)]


def _th_stats():
    idx = config.INPUT_FEATURES.index("th")
    _, _, mean, std = DATA_STATS["th"]
    return idx, mean, std


def _correct_th(x, th_index, th_mean, th_std, degrees_fn):
    th = x[:, th_index] * th_std + th_mean
    x[:, th_index] = (degrees_fn(th) - th_mean) / th_std
    return x


def _apply(x, k, flip, th_index, th_mean, th_std):
    x = x.clone()
    if flip:
        x = _correct_th(x, th_index, th_mean, th_std, lambda th: (360.0 - th) % 360.0)
        x = torch.flip(x, dims=[3])
    if k:
        x = _correct_th(x, th_index, th_mean, th_std, lambda th: (th - 90.0 * k) % 360.0)
        x = torch.rot90(x, k, dims=[2, 3])
    return x


def _invert(y, k, flip):
    if k:
        y = torch.rot90(y, -k, dims=[2, 3])
    if flip:
        y = torch.flip(y, dims=[3])
    return y


@torch.no_grad()
def tta_samples(model, images):
    th_index, th_mean, th_std = _th_stats()
    samples = []
    for k, flip in _augmentations():
        x = _apply(images, k, flip, th_index, th_mean, th_std)
        probs = torch.sigmoid(model(x))
        samples.append(_invert(probs, k, flip))
    return torch.stack(samples, dim=0)
