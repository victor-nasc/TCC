"""Next Day Wildfire Spread dataset: TFRecord ingestion, .npz caching,
train/val/test splitting, per-channel normalization, and augmentation."""

import glob
import os

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from tqdm import tqdm

from .. import config
from . import tfrecord_reader as tfr

# Fixed per-feature clip bounds + mean/std from the official Next Day
# Wildfire Spread implementation (google-research/google-research,
# simulation_research/next_day_wildfire_spread/constants.py), as
# (min_clip, max_clip, mean, std). The original authors computed these over
# their own training shards at roughly the 0.1/99.9 percentiles (or a
# physical bound where one exists, e.g. sph in [0, 1]); PrevFireMask/
# FireMask's (-1, 1, 0, 1) is a no-op by construction, consistent with this
# codebase leaving both fire-mask channels raw.
DATA_STATS = {
    "elevation": (0., 3141., 657., 649.),
    "pdsi": (-6.1, 7.9, 0., 2.7),
    "NDVI": (-9821., 9996., 5158., 2467.),
    "pr": (0.0, 44.5, 1.7, 4.5),
    "sph": (0., 1., 0.0072, 0.0043),
    "th": (0., 360.0, 190.3, 72.6),
    "tmmn": (253.2, 298.9, 281.1, 9.0),
    "tmmx": (253.2, 315.1, 295.2, 9.8),
    "vs": (0.0, 10.0, 3.9, 1.4),
    "erc": (0.0, 106., 37., 21.),
    "population": (0., 2534., 26., 155.),
    "PrevFireMask": (-1., 1., 0., 1.),
    "FireMask": (-1., 1., 0., 1.),
}


def _shard_paths(pattern):
    return sorted(glob.glob(os.path.join(config.DATASET_PATH, pattern)))


def _official_shards():
    return {
        "train": _shard_paths("*_train_*.tfrecord"),
        "val": _shard_paths("*_eval_*.tfrecord"),
        "test": _shard_paths("*_test_*.tfrecord"),
    }


def _parse_shards(paths, desc):
    size = config.IMAGE_SIZE
    xs, ys = [], []
    for path in tqdm(paths, desc=desc):
        for ex in tfr.iterate_examples(path):
            x = np.stack([ex[f].reshape(size, size) for f in config.INPUT_FEATURES], axis=0)
            y = ex[config.TARGET_FEATURE].reshape(1, size, size)
            xs.append(x)
            ys.append(y)
    if not xs:
        empty_x = np.zeros((0, len(config.INPUT_FEATURES), size, size), dtype=np.float32)
        empty_y = np.zeros((0, 1, size, size), dtype=np.float32)
        return empty_x, empty_y
    return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32)


_RANDOM_SPLIT_CACHE = {}


def _load_random_split(split):
    """Pools every shard and re-splits with a seeded permutation, reproducing
    the original notebook protocol: sklearn.train_test_split applied twice
    with run.seed, at the [train, val, test] fractions from data.data_split
    (default [0.8, 0.1, 0.1])."""
    train_frac, val_frac, test_frac = config.DATA_SPLIT
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6

    if not _RANDOM_SPLIT_CACHE:
        all_paths = sorted(sum(_official_shards().values(), []))
        X, Y = _parse_shards(all_paths, desc="Parsing TFRecords (pooled)")
        X_train, X_rest, Y_train, Y_rest = train_test_split(
            X, Y, test_size=val_frac + test_frac, random_state=config.SEED)
        X_val, X_test, Y_val, Y_test = train_test_split(
            X_rest, Y_rest, test_size=test_frac / (val_frac + test_frac), random_state=config.SEED)
        _RANDOM_SPLIT_CACHE["train"] = (X_train, Y_train)
        _RANDOM_SPLIT_CACHE["val"] = (X_val, Y_val)
        _RANDOM_SPLIT_CACHE["test"] = (X_test, Y_test)
    return _RANDOM_SPLIT_CACHE[split]


def _load_split_raw(split):
    if config.SPLIT_MODE == "official":
        shards = _official_shards()[split]
        print(f"Total TFRecord Files : {len(shards)}")
        X, Y = _parse_shards(shards, desc="Parsing TFRecords")
    elif config.SPLIT_MODE == "random":
        X, Y = _load_random_split(split)
    else:
        raise ValueError(f"Unknown data.split_mode: {config.SPLIT_MODE}")

    print(f"X Shape : {X.shape}")
    print(f"Y Shape : {Y.shape}")
    print(f"Memory Usage : {(X.nbytes + Y.nbytes) / 1e9:.2f} GB")
    return X, Y


def _load_or_build_split(split):
    path = config.cache_path(split)
    if os.path.exists(path):
        d = np.load(path)
        print(f"Loading cached {split} split from {path}")
        return d["X"], d["Y"]
    X, Y = _load_split_raw(split)
    np.savez(path, X=X, Y=Y)
    print(f"{split.capitalize()} split cached to {path}")
    return X, Y


def _official_stats():
    """Per-channel clip_min/clip_max/mean/std for the configured
    input_features, from the fixed official DATA_STATS table -- these are
    constants from the dataset's own paper/implementation, not computed
    from our train split. When data.clip is false, clip bounds are left
    wide open (+/-inf); mean/std normalization still applies regardless,
    since clipping is the only part of the official protocol this codebase
    makes ablatable."""
    n = len(config.INPUT_FEATURES)
    clip_min = np.zeros(n, dtype=np.float32)
    clip_max = np.zeros(n, dtype=np.float32)
    mean = np.zeros(n, dtype=np.float32)
    std = np.ones(n, dtype=np.float32)

    for c, name in enumerate(config.INPUT_FEATURES):
        if name not in DATA_STATS:
            raise KeyError(
                f"No official DATA_STATS entry for input feature {name!r}; "
                f"add one to src/data/data.py's DATA_STATS to use it.")
        lo, hi, m, s = DATA_STATS[name]
        clip_min[c] = lo if config.CLIP else -np.inf
        clip_max[c] = hi if config.CLIP else np.inf
        mean[c] = m
        std[c] = s

    return clip_min, clip_max, mean, std


def _rotate_th(x, k, th_index):
    """Each 90-degree CCW rotation turns the wind bearing back by 90deg."""
    if k:
        x[th_index] = (x[th_index] - 90.0 * k) % 360.0
    return x


def _flip_h_th(x, th_index):
    """Left-right flip mirrors a compass bearing about the north-south axis."""
    x[th_index] = (360.0 - x[th_index]) % 360.0
    return x


def _flip_v_th(x, th_index):
    """Up-down flip mirrors a compass bearing about the east-west axis."""
    x[th_index] = (180.0 - x[th_index]) % 360.0
    return x


def _augment(x, y, th_index):
    """Random flip / 90-degree rotation. `th` is a compass bearing, not a
    plain scalar, so its value is remapped under the same transform to stay
    spatially consistent with the rotated/flipped terrain and weather."""
    k = np.random.randint(4)
    if k:
        x = np.rot90(x, k, axes=(1, 2)).copy()
        y = np.rot90(y, k, axes=(1, 2)).copy()
        x = _rotate_th(x, k, th_index)

    if np.random.rand() < 0.5:
        x = np.flip(x, axis=2).copy()
        y = np.flip(y, axis=2).copy()
        x = _flip_h_th(x, th_index)

    if np.random.rand() < 0.5:
        x = np.flip(x, axis=1).copy()
        y = np.flip(y, axis=1).copy()
        x = _flip_v_th(x, th_index)

    return x, y


class WildfireDataset(Dataset):
    def __init__(self, X, Y, clip_min, clip_max, mean, std, augment=False):
        self.X = X
        self.Y = Y
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.mean = mean
        self.std = std
        self.augment = augment
        self.th_index = config.INPUT_FEATURES.index("th")

    def __len__(self):
        return len(self.X)

    def _normalize(self, x):
        for c in range(x.shape[0]):
            x[c] = np.clip(x[c], self.clip_min[c], self.clip_max[c])
            x[c] = (x[c] - self.mean[c]) / self.std[c]
        return x

    def __getitem__(self, idx):
        x, y = self.X[idx], self.Y[idx]

        if self.augment:
            x, y = _augment(x, y, self.th_index)

        x = self._normalize(x.astype(np.float32))

        if config.UNCERTAIN_AS_BACKGROUND:
            y = np.where(y == -1, 0, y)

        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())


def print_dataset_summary(Y_train):
    fire = int((Y_train == 1).sum())
    background = int((Y_train == 0).sum())
    uncertain = int((Y_train == -1).sum())
    total = Y_train.size
    print("Train Target Summary : ")
    print(f"Fire Pixels         : {fire}")
    print(f"Background Pixels   : {background}")
    print(f"Uncertain Pixels    : {uncertain} ({100 * uncertain / total:.4f}%, excluded from loss/metrics)")
    print(f"Fire Ratio          : {fire / total:.6f}")
    print(f"POS_WEIGHT          : {config.POS_WEIGHT:.4f}")
    print(f"Input Shape  : ({len(config.INPUT_FEATURES)}, {config.IMAGE_SIZE}, {config.IMAGE_SIZE})")
    print(f"Output Shape : (1, {config.IMAGE_SIZE}, {config.IMAGE_SIZE})")


def get_datasets():
    """Builds train/val/test WildfireDataset objects for the current config."""
    X_val, Y_val = _load_or_build_split("val")
    X_test, Y_test = _load_or_build_split("test")
    X_train, Y_train = _load_or_build_split("train")

    print_dataset_summary(Y_train)

    clip_min, clip_max, mean, std = _official_stats()

    train_ds = WildfireDataset(X_train, Y_train, clip_min, clip_max, mean, std, augment=config.AUGMENT)
    val_ds = WildfireDataset(X_val, Y_val, clip_min, clip_max, mean, std)
    test_ds = WildfireDataset(X_test, Y_test, clip_min, clip_max, mean, std)
    return train_ds, val_ds, test_ds
