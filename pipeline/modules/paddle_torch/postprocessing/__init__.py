"""Postprocessing for OCR outputs."""

try:
    from .det_postprocess import DBPostProcess
    from .rec_postprocess import CTCLabelDecode
except ImportError:
    from det_postprocess import DBPostProcess
    from rec_postprocess import CTCLabelDecode

__all__ = ["DBPostProcess", "CTCLabelDecode"]
