"""
Table Orientation Detector Module

Wrapper for WIP/table_orientation module providing fine-grained rotation detection.
Analyzes table row lines to detect small rotation angles.
"""

import os
import sys
from typing import Union, Tuple, Optional
from pathlib import Path
import numpy as np
from PIL import Image


from .table_orientation import detect_table_rotation, rotate_and_save

from configs.orientation_config import OrientationConfig


class TableOrientationDetector:
    """
    Fine-grained table orientation detector.

    Detects small rotation angles by analyzing table row lines using:
    - Canny edge detection
    - Hough line transform
    - Angle analysis of horizontal lines
    """

    def __init__(self, config: OrientationConfig):
        """
        Initialize table orientation detector.

        Args:
            config: OrientationConfig instance with detection parameters
        """
        self.config = config

    def detect(self, image: Union[str, Path, Image.Image, np.ndarray]) -> float:
        """
        Detect rotation angle of table.

        Args:
            image: Input table image (path, PIL Image, or numpy array)

        Returns:
            Rotation angle in degrees (positive = counter-clockwise)
        """
        # Save temp file if not a path
        temp_file = None
        if isinstance(image, (str, Path)):
            image_path = str(image)
        else:
            # Convert to PIL and save temporarily
            if isinstance(image, np.ndarray):
                pil_img = Image.fromarray(image)
            else:
                pil_img = image

            import tempfile

            temp_file = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            pil_img.save(temp_file.name)
            image_path = temp_file.name

        try:
            angle = detect_table_rotation(image_path)
            return float(angle)
        finally:
            # Clean up temp file
            if temp_file is not None:
                try:
                    os.unlink(temp_file.name)
                except:
                    pass

    def should_rotate(self, angle: float) -> bool:
        """
        Determine if rotation should be applied based on angle threshold.

        Args:
            angle: Detected rotation angle

        Returns:
            True if rotation should be applied, False otherwise
        """
        return abs(angle) >= self.config.table_rotation_angle_threshold

    def rotate_image(
        self, image: Union[Image.Image, np.ndarray], angle: float
    ) -> Union[Image.Image, np.ndarray]:
        """
        Rotate image by specified angle.

        Args:
            image: Input image (PIL Image or numpy array)
            angle: Rotation angle in degrees (positive = counter-clockwise)

        Returns:
            Rotated image (same type as input)
        """
        if abs(angle) < 0.01:  # Skip negligible rotations
            return image

        is_numpy = isinstance(image, np.ndarray)

        # Convert to PIL if numpy
        if is_numpy:
            pil_img = Image.fromarray(image)
        else:
            pil_img = image

        # Choose resampling method based on config
        # Note: LANCZOS may not be supported in some PIL versions for rotate()
        # Use BICUBIC as fallback (high quality alternative)
        if self.config.table_rotation_interpolation == "LANCZOS":
            resample = Image.Resampling.BICUBIC  # Use BICUBIC instead of LANCZOS
        elif self.config.table_rotation_interpolation == "BICUBIC":
            resample = Image.Resampling.BICUBIC
        else:  # BILINEAR
            resample = Image.Resampling.BILINEAR

        # Rotate with high quality
        rotated = pil_img.rotate(
            angle,  # Positive angle to correct the skew
            expand=self.config.table_rotation_expand,
            resample=resample,
            fillcolor=self.config.table_rotation_fill_color,
        )

        # Convert back to numpy if needed
        if is_numpy:
            return np.array(rotated)

        return rotated

    def detect_and_correct(
        self, image: Union[str, Path, Image.Image, np.ndarray]
    ) -> Tuple[Union[Image.Image, np.ndarray], float]:
        """
        Detect rotation angle and correct the image if needed.

        Args:
            image: Input table image

        Returns:
            Tuple of (corrected_image, rotation_applied)
            - corrected_image: Rotated image (same type as input)
            - rotation_applied: Angle that was applied (0 if no rotation)
        """
        # Load image if path
        if isinstance(image, (str, Path)):
            img = Image.open(image).convert("RGB")
            was_path = True
        elif isinstance(image, np.ndarray):
            img = image.copy()
            was_path = False
        else:
            img = image.copy()
            was_path = False

        # Detect angle (pass original image path if available for better detection)
        angle = self.detect(image)

        # Check if rotation should be applied
        if self.should_rotate(angle):
            corrected = self.rotate_image(img, angle)
            return corrected, angle
        else:
            return img, 0.0

    def batch_detect(self, images: list) -> list[float]:
        """
        Detect rotation angles for multiple images.

        Args:
            images: List of table images

        Returns:
            List of rotation angles
        """
        results = []
        for image in images:
            angle = self.detect(image)
            results.append(angle)

        return results

    def aggregate_angles(self, angles: list[float]) -> float:
        """
        Aggregate multiple rotation angles using configured method.

        Args:
            angles: List of rotation angles

        Returns:
            Aggregated angle
        """
        if not angles:
            return 0.0

        method = self.config.table_rotation_aggregation

        if method == "mean":
            return float(np.mean(angles))
        elif method == "median":
            return float(np.median(angles))
        elif method == "weighted_mean":
            # Weight by absolute value (larger angles get more weight)
            weights = np.abs(angles)
            if np.sum(weights) == 0:
                return 0.0
            return float(np.average(angles, weights=weights))
        else:
            return float(np.mean(angles))  # Default to mean
