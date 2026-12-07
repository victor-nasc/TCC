import glob
import os

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from tqdm import tqdm

from .. import config
from . import tfrecord_reader as tfr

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
    return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32)


_RANDOM_SPLIT_CACHE = {}


def _load_random_split(split):
    train_frac, val_frac, test_frac = config.DATA_SPLIT

    if not _RANDOM_SPLIT_CACHE:
        all_paths = sorted(sum(_official_shards().values(), []))
        X, Y = _parse_shards(all_paths, desc="Lendo TFRecords")
        X_train, X_rest, Y_train, Y_rest = train_test_split(
            X, Y, test_size=val_frac + test_frac, random_state=config.SPLIT_SEED)
        X_val, X_test, Y_val, Y_test = train_test_split(
            X_rest, Y_rest, test_size=test_frac / (val_frac + test_frac), random_state=config.SPLIT_SEED)
        _RANDOM_SPLIT_CACHE["train"] = (X_train, Y_train)
        _RANDOM_SPLIT_CACHE["val"] = (X_val, Y_val)
        _RANDOM_SPLIT_CACHE["test"] = (X_test, Y_test)
    return _RANDOM_SPLIT_CACHE[split]


def _load_split_raw(split):
    if config.SPLIT_MODE == "official":
        shards = _official_shards()[split]
        print(f"Arquivos TFRecord: {len(shards)}")
        X, Y = _parse_shards(shards, desc="Lendo TFRecords")
    else:
        X, Y = _load_random_split(split)

    print(f"Shape de X: {X.shape}")
    print(f"Shape de Y: {Y.shape}")
    print(f"Memoria: {(X.nbytes + Y.nbytes) / 1e9:.2f} GB")
    return X, Y


def _load_or_build_split(split):
    path = config.cache_path(split)
    if os.path.exists(path):
        d = np.load(path)
        print(f"Carregando o split {split} do cache: {path}")
        return d["X"], d["Y"]
    X, Y = _load_split_raw(split)
    np.savez(path, X=X, Y=Y)
    print(f"Split {split} salvo no cache: {path}")
    return X, Y


def _official_stats():
    n = len(config.INPUT_FEATURES)
    clip_min = np.zeros(n, dtype=np.float32)
    clip_max = np.zeros(n, dtype=np.float32)
    mean = np.zeros(n, dtype=np.float32)
    std = np.ones(n, dtype=np.float32)

    for c, name in enumerate(config.INPUT_FEATURES):
        lo, hi, m, s = DATA_STATS[name]
        clip_min[c] = lo if config.CLIP else -np.inf
        clip_max[c] = hi if config.CLIP else np.inf
        mean[c] = m
        std[c] = s

    return clip_min, clip_max, mean, std


def _rotate_th(x, k, th_index):
    if k:
        x[th_index] = (x[th_index] - 90.0 * k) % 360.0
    return x


def _flip_h_th(x, th_index):
    x[th_index] = (360.0 - x[th_index]) % 360.0
    return x


def _flip_v_th(x, th_index):
    x[th_index] = (180.0 - x[th_index]) % 360.0
    return x


def _augment(x, y, th_index):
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
    print("Pixels do treino:")
    print(f"Fogo: {fire}")
    print(f"Background: {background}")
    print(f"Incertos: {uncertain} ({100 * uncertain / total:.4f}%, fora da loss e das metricas)")
    print(f"Proporcao de fogo: {fire / total:.6f}")
    print(f"POS_WEIGHT: {config.POS_WEIGHT:.4f}")
    print(f"Input shape: ({len(config.INPUT_FEATURES)}, {config.IMAGE_SIZE}, {config.IMAGE_SIZE})")
    print(f"Output shape: (1, {config.IMAGE_SIZE}, {config.IMAGE_SIZE})")


def get_datasets():
    X_val, Y_val = _load_or_build_split("val")
    X_test, Y_test = _load_or_build_split("test")
    X_train, Y_train = _load_or_build_split("train")

    print_dataset_summary(Y_train)

    clip_min, clip_max, mean, std = _official_stats()

    train_ds = WildfireDataset(X_train, Y_train, clip_min, clip_max, mean, std, augment=config.AUGMENT)
    val_ds = WildfireDataset(X_val, Y_val, clip_min, clip_max, mean, std)
    test_ds = WildfireDataset(X_test, Y_test, clip_min, clip_max, mean, std)
    return train_ds, val_ds, test_ds
