"""Utility modules for OCR."""

try:
    from .common import *
except ImportError:
    from common import *

__all__ = ["Activation", "Hswish", "Hsigmoid", "GELU", "Swish", "get_act_fn"]
