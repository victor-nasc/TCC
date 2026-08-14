"""Model registry dispatch: `model.name` in the run config selects between
the plain SMP baseline family (src/models/deterministic.py) and a
standalone custom model (FlowMatching now; SSN/Diffusion/ProbUNet planned).
train.py and evaluate.py both go through build_model()/
all_model_names() here rather than importing a specific family directly."""

from src import config
from src.models import deterministic as _deterministic
from src.models.flow import FlowMatching

CUSTOM_MODELS = {
    "flow_matching": FlowMatching,
}


def all_model_names():
    if config.NAME == "deterministic":
        return _deterministic.all_model_names()
    return [CUSTOM_MODELS[config.NAME].__name__]


def build_model(name, in_channels=12, out_channels=1):
    if config.NAME == "deterministic":
        return _deterministic.build_model(name, in_channels, out_channels)
    assert name == CUSTOM_MODELS[config.NAME].__name__
    return CUSTOM_MODELS[config.NAME](in_channels=in_channels, out_channels=out_channels)
