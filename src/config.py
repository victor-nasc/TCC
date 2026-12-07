import hashlib
import os
import sys
import yaml
import torch
import numpy
import random

DEFAULT_CONFIG_PATH = "configs/deterministic.yaml"
CACHE_VERSION = "v2"

CONFIG_PATH = None
CONFIG_NAME = None

OUTPUT_DIR = None
CHECKPOINT_DIR = None
PRED_DIR = None
CACHE_DIR = None

def seed_everything(seed):
    random.seed(seed)
    numpy.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def _flatten(d, out):
    for k, v in d.items():
        if isinstance(v, dict):
            _flatten(v, out)
        else:
            out[k.upper()] = v
    return out


def _cache_key(module):
    parts = [
        module.DATASET_PATH, module.SPLIT_MODE, str(module.IMAGE_SIZE),
        ",".join(module.INPUT_FEATURES), module.TARGET_FEATURE,
    ]
    if module.SPLIT_MODE == "random":
        parts += [",".join(str(f) for f in module.DATA_SPLIT), str(module.SPLIT_SEED)]
    return hashlib.md5("|".join(parts).encode()).hexdigest()[:12]


def load(path=None):
    global CONFIG_PATH, CONFIG_NAME, OUTPUT_DIR, CHECKPOINT_DIR, PRED_DIR, CACHE_DIR

    path = path or DEFAULT_CONFIG_PATH
    with open(path, "r") as f:
        raw = yaml.safe_load(f)

    module = sys.modules[__name__]
    for key, value in _flatten(raw, {}).items():
        setattr(module, key, value)

    module.SPLIT_SEED = raw["data"].get("split_seed", module.SEED)

    CONFIG_PATH = path
    CONFIG_NAME = os.path.splitext(os.path.basename(path))[0]

    module.DATASET_PATH = os.environ.get("WSBF_DATASET_PATH", module.DATASET_PATH)
    module.OUTPUT_PATH = os.environ.get("WSBF_OUTPUT_ROOT", module.OUTPUT_PATH)

    run_dir = os.path.join(module.OUTPUT_PATH, CONFIG_NAME)
    CHECKPOINT_DIR = os.path.join(run_dir, "checkpoints")
    PRED_DIR = os.path.join(run_dir, "predictions")

    CACHE_DIR = os.path.join(module.OUTPUT_PATH, "cache", _cache_key(module))

    OUTPUT_DIR = run_dir
    for d in (OUTPUT_DIR, CHECKPOINT_DIR, CACHE_DIR):
        os.makedirs(d, exist_ok=True)

    module.OUTPUT_DIR = OUTPUT_DIR
    module.CHECKPOINT_DIR = CHECKPOINT_DIR
    module.PRED_DIR = PRED_DIR
    module.CACHE_DIR = CACHE_DIR

    return module


def cache_path(split):
    return os.path.join(CACHE_DIR, f"dataset_cache_{CACHE_VERSION}_{split}.npz")
