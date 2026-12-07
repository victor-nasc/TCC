from src import config
from src.models.deterministic import DeterministicBackbone
from src.models.prob_unet import ProbUNet
from src.models.ssn import SSN
from src.models.bnn import BNN
from src.models.swag import SWAG
from src.models.mc_dropout import MCDropout
from src.models.deep_ensemble import DeepEnsemble

CUSTOM_MODELS = {
    "deterministic": DeterministicBackbone,
    "prob_unet": ProbUNet,
    "ssn": SSN,
    "bnn": BNN,
    "swag": SWAG,
    "mc_dropout": MCDropout,
    "deep_ensemble": DeepEnsemble,
}


def all_model_names():
    return [CUSTOM_MODELS[config.NAME].__name__]


def build_model(name, in_channels=12, out_channels=1):
    return CUSTOM_MODELS[config.NAME](in_channels=in_channels, out_channels=out_channels)
