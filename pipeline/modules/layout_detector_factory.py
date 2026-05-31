"""
Layout Detector Factory

Provides a unified factory interface for creating layout detectors.
Supports both legacy (DocLayout-YOLO) and rapid (RapidLayout) detectors.
"""

from typing import Union, Literal
from configs.layout_config import LayoutConfig


def create_layout_detector(config: LayoutConfig):
    """
    Factory function to create the appropriate layout detector based on configuration.

    Args:
        config: LayoutConfig object with detector settings

    Returns:
        Layout detector instance (LayoutDetector or RapidLayoutDetector)

    Raises:
        ValueError: If detector_type is not supported
    """
    if config.detector_type == "legacy":
        from .layout_detection import LayoutDetector

        # Validate and cast backend to Literal type
        backend = config.backend
        if backend not in ["torch", "onnx", "openvino"]:
            raise ValueError(f"Invalid backend: {backend}")

        return LayoutDetector(
            model_path=config.model_path,
            conf_threshold=config.conf_threshold,
            iou_threshold=config.iou_threshold,
            img_size=config.img_size,
            device=config.device,
            backend=backend,  # type: ignore
        )

    elif config.detector_type == "rapid":
        from pipeline.modules.rapid_layout_detector import RapidLayoutDetector

        return RapidLayoutDetector(config=config)

    else:
        raise ValueError(
            f"Unknown detector_type: {config.detector_type}. "
            f"Supported types: 'legacy', 'rapid'"
        )


class LayoutDetectorFactory:
    """
    Factory class for creating layout detectors.
    Provides a cleaner OOP interface if preferred over the function.
    """

    @staticmethod
    def create(config: LayoutConfig):
        """
        Create a layout detector based on configuration.

        Args:
            config: LayoutConfig object with detector settings

        Returns:
            Layout detector instance
        """
        return create_layout_detector(config)

    @staticmethod
    def get_supported_detector_types():
        """Get list of supported detector types."""
        return ["legacy", "rapid"]

    @staticmethod
    def get_rapid_model_types():
        """Get list of supported RapidLayout model types."""
        return ["docstructbench", "d4la", "docsynth"]

    @staticmethod
    def get_rapid_engines():
        """Get list of supported RapidLayout inference engines."""
        return ["onnxruntime", "openvino"]

    @staticmethod
    def get_legacy_backends():
        """Get list of supported legacy detector backends."""
        return ["torch", "onnx", "openvino"]
