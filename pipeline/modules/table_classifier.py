"""
Table Classifier Module

Wrapper for WIP/table_classification module providing wired/wireless classification.
"""

import os
import sys
from typing import Union, Tuple, Optional
from pathlib import Path
import numpy as np
from PIL import Image


from .table_classification import run_table_classification

from configs.table_config import TableConfig


class TableClassifier:
    """
    Table classifier for determining wired vs wireless tables.

    Classifies table images into:
    - "wired": Tables with visible borders/gridlines
    - "wireless": Borderless tables without gridlines
    """

    def __init__(self, config: TableConfig):
        """
        Initialize table classifier.

        Args:
            config: TableConfig instance with model path and parameters
        """
        self.config = config
        self.model_path = config.table_cls_model_path
        self.backend = config.table_cls_backend

        # Validate model exists
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Table classification model not found: {self.model_path}"
            )

    def classify(
        self, image: Union[str, Path, Image.Image, np.ndarray]
    ) -> Tuple[str, float]:
        """
        Classify table as wired or wireless.

        Args:
            image: Input table image (path, PIL Image, or numpy array)

        Returns:
            Tuple of (label, confidence)
            - label: "wired" or "wireless"
            - confidence: Classification confidence (0.0-1.0)
        """
        try:
            # Run classification with specified backend
            label, confidence = run_table_classification(
                image, self.model_path, backend=self.backend
            )

            # Normalize label to lowercase and remove "table" suffix
            # Model returns "WiredTable" or "WirelessTable", we need "wired" or "wireless"
            label = str(label).lower().replace("table", "")

            return label, float(confidence)

        except Exception as e:
            raise RuntimeError(f"Table classification failed: {str(e)}") from e

    def is_confident(self, confidence: float) -> bool:
        """
        Check if classification confidence meets threshold.

        Args:
            confidence: Classification confidence score

        Returns:
            True if confidence meets threshold, False otherwise
        """
        return confidence >= self.config.classification_confidence_threshold

    def batch_classify(self, images: list) -> list[Tuple[str, float]]:
        """
        Classify multiple table images.

        Args:
            images: List of table images

        Returns:
            List of (label, confidence) tuples
        """
        results = []
        for image in images:
            label, confidence = self.classify(image)
            results.append((label, confidence))

        return results

    def classify_with_fallback(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        default: str = "wireless",
    ) -> Tuple[str, float, bool]:
        """
        Classify with fallback to default if confidence is low.

        Args:
            image: Input table image
            default: Default label if confidence is low ("wired" or "wireless")

        Returns:
            Tuple of (label, confidence, used_fallback)
            - label: Classification result or default
            - confidence: Classification confidence
            - used_fallback: True if default was used
        """
        try:
            label, confidence = self.classify(image)

            if self.is_confident(confidence):
                return label, confidence, False
            else:
                return default, confidence, True

        except Exception as e:
            # On error, use default
            return default, 0.0, True
