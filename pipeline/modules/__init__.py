"""
Module wrappers for WIP integrations.

Import lazily so tests and lightweight tooling can import ``pipeline.modules``
without immediately pulling in optional OCR/layout dependencies.
"""

from importlib import import_module


_LAZY_IMPORTS = {
    "OrientationDetector": (".orientation_detector", "OrientationDetector"),
    "RapidOCR": (".rapid_ocr", "RapidOCR"),
    "TableClassifier": (".table_classifier", "TableClassifier"),
    "TableOrientationDetector": (
        ".table_orientation_detector",
        "TableOrientationDetector",
    ),
    "WiredTableRecognizer": (".wired_table_recognizer", "WiredTableRecognizer"),
    "WirelessTableRecognizer": (
        ".wireless_table_recognizer",
        "WirelessTableRecognizer",
    ),
    "RapidTableRecognizer": (".rapidtable_recognizer", "RapidTableRecognizer"),
    "RapidLayoutDetector": (".rapid_layout_detector", "RapidLayoutDetector"),
    "create_layout_detector": (
        ".layout_detector_factory",
        "create_layout_detector",
    ),
    "LayoutDetectorFactory": (".layout_detector_factory", "LayoutDetectorFactory"),
}


def __getattr__(name):
    if name not in _LAZY_IMPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute_name = _LAZY_IMPORTS[name]
    module = import_module(module_name, __name__)
    value = getattr(module, attribute_name)
    globals()[name] = value
    return value

__all__ = [
    "OrientationDetector",
    "RapidOCR",
    "TableClassifier",
    "TableOrientationDetector",
    "WiredTableRecognizer",
    "WirelessTableRecognizer",
    "RapidTableRecognizer",
    "RapidLayoutDetector",
    "create_layout_detector",
    "LayoutDetectorFactory",
]
