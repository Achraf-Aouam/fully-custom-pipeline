"""
PaddleOCR Module

Wrapper for WIP/paddle_torch OCR module providing text detection and recognition.
"""

import os
import sys
from typing import Union, List, Tuple, Optional, Dict, Any
from pathlib import Path
import numpy as np
import cv2
from PIL import Image


from .paddle_torch.ocr import SimplePaddleOCR

from configs.ocr_config import OCRConfig


class PaddleOCR:
    """
    PaddleOCR wrapper for text detection and recognition.

    Provides a clean interface to the paddle_torch OCR system with
    comprehensive configuration support.
    """

    def __init__(self, config: OCRConfig):
        """
        Initialize PaddleOCR.

        Args:
            config: OCRConfig instance with model paths and parameters
        """
        self.config = config

        # Validate required paths
        self._validate_paths()

        # Initialize OCR engine with explicit parameters from config
        # This ensures the config instance parameters are actually used
        # instead of relying on global config_params.OCRConfig class
        self.ocr_engine = SimplePaddleOCR(
            det_model_path=config.det_model_path,
            rec_model_path=config.rec_model_path,
            char_dict_path=config.char_dict_path,
            config_path=config.config_yaml_path,
            device=config.device,
            quality_config=None,  # Don't use quality_config - we pass explicit params
            batch_size=config.rec_batch_size,
            # Explicit detection parameters from config instance
            det_limit_side_len=config.det_limit_side_len,
            det_limit_type=config.det_limit_type,
            det_thresh=config.det_thresh,
            det_box_thresh=config.det_box_thresh,
            det_max_candidates=config.det_max_candidates,
            det_unclip_ratio=config.det_unclip_ratio,
            det_use_dilation=config.det_use_dilation,
            det_score_mode=config.det_score_mode,
            det_min_size=config.det_min_size,
            det_batch_strategy=config.det_batch_strategy,
            # Explicit recognition parameters from config instance
            rec_image_shape=config.rec_image_shape,
            rec_use_space_char=config.rec_use_space_char,
        )

        # Store batch sizes and strategy for easy access
        self.det_batch_size = config.det_batch_size
        self.det_batch_strategy = config.det_batch_strategy
        self.rec_batch_size = config.rec_batch_size

    def _validate_paths(self):
        """Validate that all required model files exist."""
        paths_to_check = {
            "Detection model": self.config.det_model_path,
            "Recognition model": self.config.rec_model_path,
            "Character dictionary": self.config.char_dict_path,
            "Config YAML": self.config.config_yaml_path,
        }

        missing = []
        for name, path in paths_to_check.items():
            if not os.path.exists(path):
                missing.append(f"{name}: {path}")

        if missing:
            raise FileNotFoundError(
                f"Missing required OCR files:\n" + "\n".join(missing)
            )

    def get_active_parameters(self) -> Dict[str, Any]:
        """
        Get the active OCR parameters being used by the engine.

        Returns:
            Dictionary with detection and recognition parameters
        """
        detector = self.ocr_engine.detector
        recognizer = self.ocr_engine.recognizer

        return {
            "detection": {
                "det_limit_side_len": detector._det_limit_side_len,
                "det_limit_type": detector._det_limit_type,
                **detector._det_params,
            },
            "recognition": {
                "rec_image_shape": recognizer.rec_image_shape,
                "batch_size": recognizer.batch_size,
            },
        }

    def ocr(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        det: bool = True,
        rec: bool = True,
    ) -> List[Tuple[List, Tuple[str, float]]]:
        """
        Run OCR on image (detection + recognition).

        Args:
            image: Input image (path, numpy array, or PIL Image)
            det: Whether to run detection
            rec: Whether to run recognition

        Returns:
            List of (box, (text, confidence)) tuples
            - box: [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
            - text: Recognized text string
            - confidence: Recognition confidence (0.0-1.0)
        """
        # Convert to numpy array if needed
        img = self._prepare_image(image)

        # Run OCR
        results = self.ocr_engine.ocr(img, det=det, rec=rec)
        return results

    def detect(
        self, image: Union[str, Path, np.ndarray, Image.Image]
    ) -> Optional[np.ndarray]:
        """
        Detect text regions only.

        Args:
            image: Input image

        Returns:
            Array of text boxes [[x1,y1], [x2,y2], [x3,y3], [x4,y4]] or None
        """
        img = self._prepare_image(image)
        boxes = self.ocr_engine.detect(img)
        return boxes

    def recognize(
        self, images: Union[np.ndarray, List[np.ndarray]]
    ) -> List[Tuple[str, float]]:
        """
        Recognize text from pre-cropped images.

        Args:
            images: Single image or list of cropped text images

        Returns:
            List of (text, confidence) tuples
        """
        if not isinstance(images, list):
            images = [images]

        results = self.ocr_engine.recognize(images)
        return results

    def batch_detect(
        self, images: List[Union[str, Path, np.ndarray, Image.Image]]
    ) -> List[Optional[np.ndarray]]:
        """
        Batch detection on multiple image crops.

        Args:
            images: List of images to detect text in

        Returns:
            List of detected boxes for each image (or None if detection failed)
        """
        # Prepare all images
        prepared_images = [self._prepare_image(img) for img in images]

        # Batch detect
        results = self.ocr_engine.batch_detect(prepared_images)
        return results

    def _prepare_image(
        self, image: Union[str, Path, np.ndarray, Image.Image]
    ) -> np.ndarray:
        """
        Convert input image to numpy array in BGR format.

        Args:
            image: Input image in various formats

        Returns:
            Numpy array in BGR format
        """
        if isinstance(image, (str, Path)):
            # Load from path
            img = cv2.imread(str(image))
            if img is None:
                raise ValueError(f"Failed to load image from: {image}")
            return img

        elif isinstance(image, Image.Image):
            # Convert PIL to numpy (RGB -> BGR)
            img_rgb = np.array(image.convert("RGB"))
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            return img_bgr

        elif isinstance(image, np.ndarray):
            # Assume already in correct format
            return image

        else:
            raise TypeError(
                f"Unsupported image type: {type(image)}. "
                "Expected str, Path, np.ndarray, or PIL.Image"
            )

    def batch_ocr(
        self, images: List[Union[str, Path, np.ndarray, Image.Image]]
    ) -> List[List[Tuple[List, Tuple[str, float]]]]:
        """
        Full batch OCR (detection + recognition) on multiple crops.

        This is the efficient batched version that processes all images together
        for both detection and recognition.

        Args:
            images: List of images to process

        Returns:
            List of OCR results for each image, where each result is:
            [(box, (text, confidence)), ...]
        """
        # Prepare all images
        prepared_images = [self._prepare_image(img) for img in images]

        # Batch OCR (uses batched detection + batched recognition)
        results = self.ocr_engine.batch_ocr(prepared_images)
        return results

    def extract_text_only(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        line_threshold: int = 10,
        use_reading_order: bool = True,
    ) -> str:
        """
        Extract only text from image with proper reading order.

        Args:
            image: Input image
            line_threshold: Maximum vertical distance (pixels) to consider text on same line
            use_reading_order: Whether to sort text in reading order (top-to-bottom, left-to-right).
                              If False, uses raw OCR order (not recommended).

        Returns:
            Extracted text as string with proper line breaks
        """
        results = self.ocr(image)

        if not results:
            return ""

        if not use_reading_order:
            # Legacy behavior: simple join (not recommended)
            texts = [text for _, (text, _) in results]
            return " ".join(texts)

        # Sort and group results into lines
        return self._extract_text_with_reading_order(results, line_threshold)

    def _extract_text_with_reading_order(
        self, ocr_results: List[Tuple[List, Tuple[str, float]]], line_threshold: int
    ) -> str:
        """
        Extract text from OCR results with proper reading order.
        Groups words into lines and joins appropriately.

        Args:
            ocr_results: List of (box, (text, confidence)) tuples
            line_threshold: Maximum vertical distance (pixels) to consider text on same line

        Returns:
            Extracted text with proper line breaks
        """
        if not ocr_results:
            return ""

        try:
            from .table_rec_wire.utils.ocr_mapper import sort_ocr_regions_reading_order

            # Sort results in proper reading order
            sorted_results = sort_ocr_regions_reading_order(ocr_results, line_threshold)
        except ImportError:
            # Fallback: if import fails, use simple sorting
            sorted_results = self._simple_sort_reading_order(ocr_results)

        if not sorted_results:
            return ""

        # Group sorted results into lines based on vertical proximity
        lines = []
        current_line_texts = []
        current_line_y = None

        for box, (text, confidence) in sorted_results:
            box_array = np.array(box)
            center_y = np.mean(box_array[:, 1])

            if current_line_y is None:
                # First word
                current_line_texts.append(text)
                current_line_y = center_y
            else:
                # Check if this word is on the same line
                vertical_distance = abs(center_y - current_line_y)

                if vertical_distance <= line_threshold:
                    # Same line - add with space
                    current_line_texts.append(text)
                else:
                    # New line - save current line and start new one
                    lines.append(" ".join(current_line_texts))
                    current_line_texts = [text]
                    current_line_y = center_y

        # Don't forget the last line
        if current_line_texts:
            lines.append(" ".join(current_line_texts))

        # Join lines with newline
        return "\n".join(lines)

    def _simple_sort_reading_order(
        self, ocr_results: List[Tuple[List, Tuple[str, float]]]
    ) -> List[Tuple[List, Tuple[str, float]]]:
        """
        Simple fallback sorting by vertical then horizontal position.
        Used if the advanced sorting utility is not available.

        Args:
            ocr_results: List of (box, (text, confidence)) tuples

        Returns:
            Sorted list of OCR results
        """
        results_with_coords = []
        for box, (text, confidence) in ocr_results:
            box_array = np.array(box)
            center_x = np.mean(box_array[:, 0])
            center_y = np.mean(box_array[:, 1])
            results_with_coords.append(
                {
                    "box": box,
                    "text": text,
                    "conf": confidence,
                    "x": center_x,
                    "y": center_y,
                }
            )

        # Sort by y (top to bottom), then x (left to right)
        results_with_coords.sort(key=lambda r: (r["y"], r["x"]))

        # Reconstruct results
        return [(r["box"], (r["text"], r["conf"])) for r in results_with_coords]

    def get_text_with_confidence(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        min_confidence: float = 0.0,
    ) -> List[Tuple[str, float]]:
        """
        Get text and confidence scores, optionally filtered by confidence.

        Args:
            image: Input image
            min_confidence: Minimum confidence threshold (0.0-1.0)

        Returns:
            List of (text, confidence) tuples
        """
        results = self.ocr(image)

        if not results:
            return []

        filtered = [
            (text, conf) for _, (text, conf) in results if conf >= min_confidence
        ]

        return filtered

    def get_structured_results(
        self, image: Union[str, Path, np.ndarray, Image.Image]
    ) -> List[Dict[str, Any]]:
        """
        Get OCR results in structured dictionary format.

        Args:
            image: Input image

        Returns:
            List of dictionaries with keys: 'box', 'text', 'confidence'
        """
        results = self.ocr(image)

        structured = []
        for box, (text, conf) in results:
            structured.append(
                {
                    "box": box,
                    "text": text,
                    "confidence": float(conf),
                    "polygon": box,  # Alias for compatibility
                }
            )

        return structured
