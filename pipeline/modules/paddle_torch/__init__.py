"""
Simplified PaddleOCR PyTorch Implementation

A streamlined PyTorch implementation of PaddleOCR focused on English and French text recognition.
Supports only the essential architectures needed for these languages.
"""

from .ocr import SimplePaddleOCR, TextDetector, TextRecognizer, BaseOCR
from .base_model import BaseModel

# Alias for backward compatibility
PaddleOCR = SimplePaddleOCR

__version__ = "1.0.0"
__all__ = [
    "SimplePaddleOCR",
    "PaddleOCR",
    "TextDetector",
    "TextRecognizer",
    "BaseOCR",
    "BaseModel",
]
