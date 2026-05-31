"""
RapidLayout Detector Module

Wraps the RapidLayout class to provide a unified interface compatible
with the existing LayoutDetector for seamless integration.
"""

import numpy as np
from typing import List, Dict, Any
from pathlib import Path

from .rapid_layout import RapidLayout, RapidLayoutInput
from .rapid_layout.utils.typings import ModelType, EngineType, RapidLayoutOutput

from configs.layout_config import LayoutConfig


class RapidLayoutDetector:
    """
    RapidLayout-based layout detector with unified interface.

    Supports multiple model flavors:
    - docstructbench: DocLayout-YOLO trained on DocStructBench (10 classes)
    - d4la: DocLayout-YOLO trained on D4LA dataset (28 specialized classes)
    - docsynth: DocLayout-YOLO trained on DocSynth dataset

    Supports multiple inference engines:
    - onnxruntime: ONNX Runtime
    - openvino: OpenVINO (faster on CPU)
    """

    # Model type mapping
    MODEL_TYPE_MAP = {
        "docstructbench": ModelType.DOCLAYOUT_DOCSTRUCTBENCH,
        "d4la": ModelType.DOCLAYOUT_D4LA,
        "docsynth": ModelType.DOCLAYOUT_DOCSYNTH,
    }

    # Engine type mapping
    ENGINE_TYPE_MAP = {
        "onnxruntime": EngineType.ONNXRUNTIME,
        "openvino": EngineType.OPENVINO,
    }

    def __init__(self, config: LayoutConfig):
        """
        Initialize the RapidLayout detector.

        Args:
            config: LayoutConfig object with rapid layout settings
        """
        self.config = config

        # Map config values to RapidLayout types
        model_type = self.MODEL_TYPE_MAP.get(
            config.rapid_model_type, ModelType.DOCLAYOUT_DOCSTRUCTBENCH
        )
        engine_type = self.ENGINE_TYPE_MAP.get(config.rapid_engine, EngineType.OPENVINO)

        # Prepare engine configuration
        engine_cfg = config.rapid_engine_cfg.copy() if config.rapid_engine_cfg else {}

        # Add device configuration for OpenVINO
        if engine_type == EngineType.OPENVINO:
            if "device" not in engine_cfg:
                engine_cfg["device"] = "CPU"  # Default to CPU for OpenVINO

        # Create RapidLayout input config
        rapid_input = RapidLayoutInput(
            model_type=model_type,
            model_dir_or_path=config.rapid_model_path,  # None uses built-in models
            engine_type=engine_type,
            engine_cfg=engine_cfg,
            conf_thresh=config.conf_threshold,
            iou_thresh=config.iou_threshold,
        )

        # Initialize RapidLayout
        self.layout_engine = RapidLayout(cfg=rapid_input)

        # Get model info for logging
        self.model_type_name = config.rapid_model_type
        self.engine_name = config.rapid_engine

        print(
            f"RapidLayout initialized with model: {self.model_type_name}, engine: {self.engine_name}"
        )

    def detect(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect layout elements in an image.

        Args:
            image: Input image as numpy array (BGR format, HWC)

        Returns:
            List of detection dictionaries with keys:
                - 'class': class name
                - 'bbox': [x0, y0, x1, y1]
                - 'confidence': confidence score
        """
        # Run RapidLayout inference
        result: RapidLayoutOutput = self.layout_engine(image)

        # Convert RapidLayout output to standard format
        detections = []

        if (
            result.boxes is not None
            and result.class_names is not None
            and result.scores is not None
        ):
            for bbox, class_name, score in zip(
                result.boxes, result.class_names, result.scores
            ):
                # RapidLayout returns boxes as [x0, y0, x1, y1]
                detection = {
                    "class": class_name,
                    "bbox": bbox,  # Already in correct format
                    "confidence": float(score),
                }
                detections.append(detection)

        return detections

    def __call__(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect layout elements (callable interface).

        Args:
            image: Input image as numpy array

        Returns:
            List of detection dictionaries
        """
        return self.detect(image)

    @property
    def class_names(self) -> Dict[int, str]:
        """
        Get class name mapping (for compatibility with legacy detector).

        Note: RapidLayout doesn't use integer class IDs in the same way,
        so this creates a mapping from the class names it can detect.
        """
        # Get the labels from the session
        if hasattr(self.layout_engine, "session") and hasattr(
            self.layout_engine.session, "characters"
        ):
            labels = self.layout_engine.session.characters
            return {i: label for i, label in enumerate(labels)}
        return {}

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        return {
            "detector_type": "rapid",
            "model_type": self.model_type_name,
            "engine": self.engine_name,
            "conf_threshold": self.config.conf_threshold,
            "iou_threshold": self.config.iou_threshold,
            "class_names": list(self.class_names.values()),
        }
