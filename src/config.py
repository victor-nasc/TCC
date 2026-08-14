import os
import sys
import yaml
import torch
import numpy
import random

DEFAULT_CONFIG_PATH = "configs/deterministic.yaml"
CACHE_VERSION = "v2"

default_protocol = {
    "split_mode": "official",
    "clip": True,
    "uncertain_as_background": False,
}

CONFIG_PATH = None
CONFIG_NAME = None

OUTPUT_DIR = None
CHECKPOINT_DIR = None
LOG_DIR = None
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


def _uses_default_protocol():
    return (
        SPLIT_MODE == default_protocol["split_mode"]
        and CLIP == default_protocol["clip"]
        and UNCERTAIN_AS_BACKGROUND == default_protocol["uncertain_as_background"]
    )


def load(path=None):
    """Loads one YAML run config into this module's globals.

    Both entry points (train.py, evaluate.py) call this first.
    Nested YAML sections are flattened into flat, uppercased module globals
    (config.BATCH_SIZE, config.DEVICE, ...) so call sites never touch the
    raw YAML dict.
    """
    global CONFIG_PATH, CONFIG_NAME, OUTPUT_DIR, CHECKPOINT_DIR, LOG_DIR, PRED_DIR, CACHE_DIR

    path = path or DEFAULT_CONFIG_PATH
    with open(path, "r") as f:
        raw = yaml.safe_load(f)

    module = sys.modules[__name__]
    for key, value in _flatten(raw, {}).items():
        setattr(module, key, value)

    CONFIG_PATH = path
    CONFIG_NAME = os.path.splitext(os.path.basename(path))[0]

    module.DATASET_PATH = os.environ.get("WSBF_DATASET_PATH", module.DATASET_PATH)
    module.OUTPUT_PATH = os.environ.get("WSBF_OUTPUT_ROOT", module.OUTPUT_PATH)

    run_dir = os.path.join(module.OUTPUT_PATH, CONFIG_NAME)
    CHECKPOINT_DIR = os.path.join(run_dir, "checkpoints")
    LOG_DIR = os.path.join(run_dir, "logs")
    PRED_DIR = os.path.join(run_dir, "predictions")

    shared_cache = os.path.join(module.OUTPUT_PATH, "cache")
    CACHE_DIR = shared_cache if _uses_default_protocol() else os.path.join(shared_cache, CONFIG_NAME)

    OUTPUT_DIR = run_dir
    for d in (OUTPUT_DIR, CHECKPOINT_DIR, LOG_DIR, PRED_DIR, CACHE_DIR):
        os.makedirs(d, exist_ok=True)

    module.OUTPUT_DIR = OUTPUT_DIR
    module.CHECKPOINT_DIR = CHECKPOINT_DIR
    module.LOG_DIR = LOG_DIR
    module.PRED_DIR = PRED_DIR
    module.CACHE_DIR = CACHE_DIR

    return module


def cache_path(split):
    return os.path.join(CACHE_DIR, f"dataset_cache_{CACHE_VERSION}_{split}.npz")
