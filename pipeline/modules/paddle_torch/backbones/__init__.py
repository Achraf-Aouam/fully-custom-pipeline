"""OCR backbone networks."""

try:
    from .det_mobilenet_v3 import MobileNetV3
    from .rec_lcnetv3 import PPLCNetV3
except ImportError:
    from det_mobilenet_v3 import MobileNetV3
    from rec_lcnetv3 import PPLCNetV3

__all__ = ["MobileNetV3", "PPLCNetV3"]


def build_backbone(config, model_type="det"):
    """Build backbone network from config."""
    backbone_name = config.pop("name")

    if backbone_name == "MobileNetV3":
        return MobileNetV3(**config)
    elif backbone_name == "PPLCNetV3":
        return PPLCNetV3(**config)
    else:
        raise NotImplementedError(f"Backbone '{backbone_name}' is not implemented")
