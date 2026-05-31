"""
Orientation Detector Module

Wrapper for WIP/orientation module providing page-level orientation detection.
Detects 4-class rotation: 0°, 90°, 180°, 270°.
"""

import os
import sys
from typing import Union, Tuple, Optional
from pathlib import Path
import numpy as np
from PIL import Image

from .orientation import run_orientation_classification

from configs.orientation_config import OrientationConfig


class OrientationDetector:
    """
    Page orientation detector for document images.

    Detects rotation class (0°, 90°, 180°, 270°) using a CNN model.
    """

    def __init__(self, config: OrientationConfig):
        """
        Initialize orientation detector.

        Args:
            config: OrientationConfig instance with model path and parameters
        """
        self.config = config
        self.model_path = config.page_orientation_model_path

        # Validate model exists
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Orientation model not found: {self.model_path}")

    def detect(
        self, image: Union[str, Path, Image.Image, np.ndarray]
    ) -> Tuple[int, float]:
        """
        Detect orientation of the image.

        Args:
            image: Input image (path, PIL Image, or numpy array)

        Returns:
            Tuple of (rotation_angle, confidence)
            - rotation_angle: One of [0, 90, 180, 270] degrees
            - confidence: Detection confidence score (0.0-1.0)
        """
        try:
            # Run orientation classification
            angle, confidence = run_orientation_classification(image, self.model_path)

            return int(angle), float(confidence)

        except Exception as e:
            raise RuntimeError(f"Orientation detection failed: {str(e)}") from e

    def should_rotate(self, angle: int, confidence: float) -> bool:
        """
        Determine if rotation should be applied based on confidence.

        Args:
            angle: Detected rotation angle
            confidence: Detection confidence

        Returns:
            True if rotation should be applied, False otherwise
        """
        # Skip rotation if angle is 0
        if angle == 0:
            return False

        # Check confidence threshold
        return confidence >= self.config.page_orientation_confidence_threshold

    def rotate_image(
        self, image: Union[Image.Image, np.ndarray], angle: int
    ) -> Union[Image.Image, np.ndarray]:
        """
        Rotate image by specified angle.

        Args:
            image: Input image (PIL Image or numpy array)
            angle: Rotation angle (0, 90, 180, 270)

        Returns:
            Rotated image (same type as input)
        """
        if angle == 0:
            return image

        is_numpy = isinstance(image, np.ndarray)

        # Convert to PIL if numpy
        if is_numpy:
            pil_img = Image.fromarray(image)
        else:
            pil_img = image

        # Rotate (PIL rotates counter-clockwise, but we want clockwise correction)
        # So we rotate by negative angle to correct the orientation
        rotated = pil_img.rotate(-angle, expand=True, resample=Image.BICUBIC)

        # Convert back to numpy if needed
        if is_numpy:
            return np.array(rotated)

        return rotated

    def detect_and_correct(
        self, image: Union[str, Path, Image.Image, np.ndarray]
    ) -> Tuple[Union[Image.Image, np.ndarray], int, float]:
        """
        Detect orientation and correct the image if needed.

        Args:
            image: Input image

        Returns:
            Tuple of (corrected_image, rotation_applied, confidence)
            - corrected_image: Rotated image (same type as input)
            - rotation_applied: Angle that was applied (0 if no rotation)
            - confidence: Detection confidence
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

        # Detect orientation
        angle, confidence = self.detect(image)

        # Check if rotation should be applied
        if self.should_rotate(angle, confidence):
            corrected = self.rotate_image(img, angle)
            return corrected, angle, confidence
        else:
            return img, 0, confidence

    def batch_detect(self, images: list) -> list[Tuple[int, float]]:
        """
        Detect orientation for multiple images.

        Args:
            images: List of images

        Returns:
            List of (angle, confidence) tuples
        """
        results = []
        for image in images:
            angle, confidence = self.detect(image)
            results.append((angle, confidence))

        return results
