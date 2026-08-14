"""SMP baseline registry. Which architectures are trained and which encoder
backbone they share both come from config (`smp.encoder_name` / `smp.architectures`
-- see configs/deterministic.yaml)."""

import segmentation_models_pytorch as smp

from src import config

_SMP_CLASSES = {
    "UNet": smp.Unet,
    "UNetPlusPlus": smp.UnetPlusPlus,
    "SegFormer": smp.Segformer,
    "MAnet": smp.MAnet,
    "FPN": smp.FPN,
    "PSPNet": smp.PSPNet,
    "LinkNet": smp.Linknet,
    "DeepLabV3": smp.DeepLabV3,
    "DeepLabV3Plus": smp.DeepLabV3Plus,
}


def all_model_names():
    return list(config.ARCHITECTURES)


def build_model(name, in_channels=12, out_channels=1):
    assert name in config.ARCHITECTURES
    return _SMP_CLASSES[name](
        encoder_name=config.ENCODER_NAME,
        encoder_weights=None,
        in_channels=in_channels,
        classes=out_channels,
    )
