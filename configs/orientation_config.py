"""
Configuration for orientation detection and correction modules.
"""

from dataclasses import dataclass
from typing import Literal, Optional
import json


@dataclass
class OrientationConfig:
    """Orientation detection and correction configuration."""

    # ==================== PAGE ORIENTATION (4-class) ====================
    page_orientation_model_path: str = "models/orientation/PP-LCNet_x1_0_doc_ori.onnx"
    page_orientation_confidence_threshold: float = 0.7
    """Minimum confidence to apply rotation.
    If confidence < threshold, skip rotation
    """

    page_orientation_batch_processing: bool = False

    # Preprocessing
    page_orientation_image_size: tuple = (224, 224)
    page_orientation_normalize_mean: Optional[list] = None  # [0.485, 0.456, 0.406]
    page_orientation_normalize_std: Optional[list] = None  # [0.229, 0.224, 0.225]

    # ==================== TABLE ORIENTATION (Fine-grained) ====================
    # Line detection parameters
    table_canny_threshold1: int = 50
    table_canny_threshold2: int = 150
    table_canny_aperture: int = 3

    # Hough Transform parameters
    table_hough_threshold: int = 100
    table_hough_min_line_length_ratio: float = 0.2  # ratio of image width
    table_hough_max_line_gap: int = 15

    # Angle filtering
    table_horizontal_angle_threshold: float = 10.0  # degrees
    """Only consider lines within ±N degrees of horizontal"""

    table_min_line_length_ratio: float = 0.25  # ratio of image width
    """Minimum line length to consider (as ratio of image width)"""

    # Rotation application
    table_rotation_angle_threshold: float = 0.5  # degrees
    """Minimum angle to trigger rotation. Ignore smaller angles."""

    table_rotation_aggregation: Literal["mean", "median", "weighted_mean"] = "mean"
    """Method to aggregate multiple table rotation angles."""

    # Rotation quality
    table_rotation_interpolation: Literal["LANCZOS", "BICUBIC", "BILINEAR"] = "BICUBIC"
    table_rotation_expand: bool = True  # Expand canvas to fit rotated image
    table_rotation_fill_color: tuple = (255, 255, 255)  # RGB

    # ==================== FALLBACK STRATEGY ====================
    orientation_detection_timeout: float = 10.0  # seconds
    skip_on_timeout: bool = True
    fallback_to_no_rotation: bool = True

    def __post_init__(self):
        """Set default values for list/tuple fields."""
        if self.page_orientation_normalize_mean is None:
            self.page_orientation_normalize_mean = [0.485, 0.456, 0.406]

        if self.page_orientation_normalize_std is None:
            self.page_orientation_normalize_std = [0.229, 0.224, 0.225]

    def validate(self) -> tuple[bool, list[str]]:
        """
        Validate configuration parameters.

        Returns:
            Tuple of (is_valid, error_messages)
        """
        errors = []

        # Validate page orientation settings
        if not 0.0 <= self.page_orientation_confidence_threshold <= 1.0:
            errors.append(
                "page_orientation_confidence_threshold must be between 0.0 and 1.0"
            )

        if len(self.page_orientation_image_size) != 2:
            errors.append(
                "page_orientation_image_size must be a tuple of (height, width)"
            )

        # Validate Canny parameters
        if self.table_canny_threshold1 < 0:
            errors.append("table_canny_threshold1 must be >= 0")

        if self.table_canny_threshold2 < self.table_canny_threshold1:
            errors.append("table_canny_threshold2 must be >= table_canny_threshold1")

        if self.table_canny_aperture not in [3, 5, 7]:
            errors.append("table_canny_aperture must be 3, 5, or 7")

        # Validate Hough parameters
        if self.table_hough_threshold < 0:
            errors.append("table_hough_threshold must be >= 0")

        if not 0.0 <= self.table_hough_min_line_length_ratio <= 1.0:
            errors.append(
                "table_hough_min_line_length_ratio must be between 0.0 and 1.0"
            )

        if self.table_hough_max_line_gap < 0:
            errors.append("table_hough_max_line_gap must be >= 0")

        # Validate angle filtering
        if not 0.0 <= self.table_horizontal_angle_threshold <= 90.0:
            errors.append(
                "table_horizontal_angle_threshold must be between 0.0 and 90.0"
            )

        if not 0.0 <= self.table_min_line_length_ratio <= 1.0:
            errors.append("table_min_line_length_ratio must be between 0.0 and 1.0")

        # Validate rotation settings
        if self.table_rotation_angle_threshold < 0.0:
            errors.append("table_rotation_angle_threshold must be >= 0.0")

        # Validate fill color
        if len(self.table_rotation_fill_color) != 3:
            errors.append("table_rotation_fill_color must be RGB tuple (r, g, b)")

        for val in self.table_rotation_fill_color:
            if not 0 <= val <= 255:
                errors.append("table_rotation_fill_color values must be 0-255")
                break

        # Validate timeout
        if self.orientation_detection_timeout <= 0:
            errors.append("orientation_detection_timeout must be > 0")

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
    def from_dict(cls, config_dict: dict) -> "OrientationConfig":
        """Create configuration from dictionary."""
        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered_dict = {k: v for k, v in config_dict.items() if k in valid_fields}
        return cls(**filtered_dict)

    @classmethod
    def from_json(cls, filepath: str) -> "OrientationConfig":
        """Load configuration from JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)
