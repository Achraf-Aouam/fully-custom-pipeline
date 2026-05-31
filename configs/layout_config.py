"""
Configuration for layout detection module.
"""

from dataclasses import dataclass
from typing import Optional, Literal
import json


@dataclass
class LayoutConfig:
    """Layout detection configuration."""

    # ==================== LAYOUT DETECTOR TYPE ====================
    detector_type: Literal["legacy", "rapid"] = "legacy"
    """Layout detector type:
    - 'legacy': Use existing DocLayout-YOLO detector with torch/onnx/openvino backends
    - 'rapid': Use RapidLayout with multiple model flavors and openvino/onnxruntime engines
    """

    # ==================== LEGACY MODEL SETTINGS ====================
    # Used when detector_type="legacy"
    model_path: str = (
        # "models/Layout/YOLO/doclayout_yolo_docstructbench_imgsz1280_2501.pt"
        # "models/Layout/YOLO/exported/doclayout_yolo_fp32.onnx"
        "models/Layout/YOLO/exported/doclayout_yolo_fp32.xml"
    )
    device: str = "cpu"  # "cuda", "cpu", or "cuda:0"
    backend: str = "openvino"  # "torch", "onnx", or "openvino" (2x faster)
    """Inference backend for legacy detector: 
    - 'torch': PyTorch (default, requires .pt model)
    - 'onnx': ONNX Runtime (requires .onnx model)  
    - 'openvino': OpenVINO (2x faster, requires .xml model)
    """

    # ==================== RAPID LAYOUT SETTINGS ====================
    # Used when detector_type="rapid"
    rapid_model_type: Literal["docstructbench", "d4la", "docsynth"] = "d4la"
    """RapidLayout model flavor:
    - 'docstructbench': DocLayout-YOLO trained on DocStructBench (1024x1024)
      Classes: title, text, abandon, figure, figure_caption, table, table_caption, 
               table_footnote, isolate_formula, formula_caption
    - 'd4la': DocLayout-YOLO trained on D4LA dataset (1600x1600)
      Classes: 28 specialized classes including DocTitle, ParaTitle, ParaText, Table, Figure, etc.
    - 'docsynth': DocLayout-YOLO trained on DocSynth dataset (1120x1120)
      Classes: Similar to docstructbench
    """

    rapid_engine: Literal["onnxruntime", "openvino"] = "openvino"
    """RapidLayout inference engine:
    - 'onnxruntime': ONNX Runtime
    - 'openvino': OpenVINO (faster on CPU)
    """

    rapid_model_path: Optional[str] = None
    """Optional custom path to RapidLayout ONNX model. If None, uses built-in models."""

    rapid_engine_cfg: Optional[dict] = None
    """Optional engine configuration for RapidLayout (device, threads, cache_dir, etc.)"""

    # ==================== DETECTION PARAMETERS ====================
    conf_threshold: float = 0.2
    """Confidence threshold for detections (0.0-1.0).
    Lower = more detections (may include false positives)
    Higher = fewer but more confident detections
    Recommended: 0.15-0.3 for general use
    """

    iou_threshold: float = 0.45
    """IoU threshold for Non-Maximum Suppression (0.0-1.0).
    Lower = more aggressive NMS (fewer overlapping boxes)
    Higher = less aggressive NMS (may keep overlapping boxes)
    Recommended: 0.4-0.5 for layout detection
    """

    img_size: int = 1280
    """Input image size for model inference.
    Higher = better detection of small elements, slower
    Lower = faster but may miss small elements
    Common values: 640, 960, 1280, 1600
    """

    # ==================== POSTPROCESSING PARAMETERS ====================
    merge_text_blocks: bool = True
    text_merge_vertical_threshold: int = 20  # pixels
    text_merge_horizontal_overlap: float = 0.5  # ratio

    merge_table_blocks: bool = True
    table_merge_vertical_threshold: int = 30  # pixels
    table_merge_horizontal_overlap: float = 0.7  # ratio

    # ==================== FILTERING ====================
    min_box_area: int = 100  # minimum area in pixels
    min_box_width: int = 10  # minimum width in pixels
    min_box_height: int = 10  # minimum height in pixels

    # Filter specific classes
    filter_classes: Optional[list] = None  # e.g., ["abandon"] to remove

    # ==================== VISUALIZATION ====================
    viz_line_width: int = 2
    viz_font_size: int = 12
    viz_save_format: str = "png"
    viz_dpi: int = 300

    def __post_init__(self):
        """Initialize optional fields."""
        if self.rapid_engine_cfg is None:
            self.rapid_engine_cfg = {}

    def validate(self) -> tuple[bool, list[str]]:
        """
        Validate configuration parameters.

        Returns:
            Tuple of (is_valid, error_messages)
        """
        errors = []

        # Validate detector type
        if self.detector_type not in ["legacy", "rapid"]:
            errors.append("detector_type must be 'legacy' or 'rapid'")

        # Validate legacy settings
        if self.detector_type == "legacy":
            # Validate thresholds
            if not 0.0 <= self.conf_threshold <= 1.0:
                errors.append("conf_threshold must be between 0.0 and 1.0")

            if not 0.0 <= self.iou_threshold <= 1.0:
                errors.append("iou_threshold must be between 0.0 and 1.0")

            # Validate image size
            if self.img_size < 320 or self.img_size > 2560:
                errors.append("img_size should be between 320 and 2560")

            # Validate device
            if self.device not in ["cuda", "cpu"] and not self.device.startswith(
                "cuda:"
            ):
                errors.append(f"Invalid device: {self.device}")

            # Validate backend
            if self.backend not in ["torch", "onnx", "openvino"]:
                errors.append(f"Invalid backend: {self.backend}")

        # Validate rapid layout settings
        if self.detector_type == "rapid":
            if self.rapid_model_type not in ["docstructbench", "d4la", "docsynth"]:
                errors.append(
                    "rapid_model_type must be 'docstructbench', 'd4la', or 'docsynth'"
                )

            if self.rapid_engine not in ["onnxruntime", "openvino"]:
                errors.append("rapid_engine must be 'onnxruntime' or 'openvino'")

            # Validate thresholds for rapid layout too
            if not 0.0 <= self.conf_threshold <= 1.0:
                errors.append("conf_threshold must be between 0.0 and 1.0")

            if not 0.0 <= self.iou_threshold <= 1.0:
                errors.append("iou_threshold must be between 0.0 and 1.0")

        # Validate postprocessing thresholds
        if self.text_merge_vertical_threshold < 0:
            errors.append("text_merge_vertical_threshold must be >= 0")

        if not 0.0 <= self.text_merge_horizontal_overlap <= 1.0:
            errors.append("text_merge_horizontal_overlap must be between 0.0 and 1.0")

        if self.table_merge_vertical_threshold < 0:
            errors.append("table_merge_vertical_threshold must be >= 0")

        if not 0.0 <= self.table_merge_horizontal_overlap <= 1.0:
            errors.append("table_merge_horizontal_overlap must be between 0.0 and 1.0")

        # Validate filtering
        if self.min_box_area < 0:
            errors.append("min_box_area must be >= 0")

        if self.min_box_width < 0:
            errors.append("min_box_width must be >= 0")

        if self.min_box_height < 0:
            errors.append("min_box_height must be >= 0")

        # Validate visualization
        if self.viz_line_width < 1:
            errors.append("viz_line_width must be >= 1")

        if self.viz_font_size < 1:
            errors.append("viz_font_size must be >= 1")

        if self.viz_dpi < 72:
            errors.append("viz_dpi must be >= 72")

        return len(errors) == 0, errors

    def to_dict(self) -> dict:
        """Convert configuration to dictionary."""
        return {
            field_name: getattr(self, field_name)
            for field_name in self.__dataclass_fields__
        }

    def to_json(self, filepath: str):
        """Save configuration to JSON file."""
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, config_dict: dict) -> "LayoutConfig":
        """Create configuration from dictionary."""
        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered_dict = {k: v for k, v in config_dict.items() if k in valid_fields}
        return cls(**filtered_dict)

    @classmethod
    def from_json(cls, filepath: str) -> "LayoutConfig":
        """Load configuration from JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)
