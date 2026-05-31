"""
Wired Table Recognizer Module

Wrapper for WIP/table_rec_wire module providing algorithm-based table recognition.
For tables with visible borders/gridlines.
"""

import sys
from typing import Union, Optional, List, Dict, Any
from pathlib import Path
import numpy as np
from PIL import Image
import cv2


from .table_rec_wire.recognizer import WiredTableRecognizer as _WiredTableRecognizer

from configs.table_config import TableConfig


class WiredTableRecognizer:
    """
    Wired table recognizer for tables with visible borders.

    Uses algorithm-based approach:
    - Detects horizontal and vertical lines
    - Finds line intersections to build grid
    - Maps OCR text to cells
    - Detects merged cells
    - Generates HTML table
    """

    def __init__(self, config: TableConfig, ocr_engine=None):
        """
        Initialize wired table recognizer.

        Args:
            config: TableConfig instance with recognition parameters
            ocr_engine: Optional pre-initialized OCR engine (PaddleOCR wrapper)
        """
        self.config = config
        self.ocr_engine = ocr_engine

        # Initialize recognizer with config parameters
        self.recognizer = _WiredTableRecognizer(
            h_threshold=config.wired_h_threshold,
            h_min_length=config.wired_h_min_length,
            v_threshold=config.wired_v_threshold,
            v_min_length=config.wired_v_min_length,
            v_min_spacing=config.wired_v_min_spacing,
            v_min_length_threshold=config.wired_v_min_length_threshold,
            merge_h_max_diff=config.wired_merge_h_max_diff,
            merge_v_max_diff=config.wired_merge_v_max_diff,
            line_threshold=config.wired_line_threshold,
            ocr_device=config.device if hasattr(config, "device") else "cpu",
        )

    def recognize(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        ocr_results: Optional[List] = None,
    ) -> Dict[str, Any]:
        """
        Recognize table structure from image.

        Args:
            image: Table image (path, PIL Image, or numpy array)
            ocr_results: Optional pre-computed OCR results
                        Format: List of (box, (text, confidence))

        Returns:
            Dictionary with:
                - 'html': HTML table string
                - 'success': Whether recognition succeeded
                - 'error': Error message if failed
                - 'structure': Detected table structure (optional)
        """
        try:
            print(
                f"📋 TABLE WAS RECEIVED, BORDER INFER IS ON: {self.recognizer.infer_borders}"
            )

            # Prepare image
            img_array = self._prepare_image(image)

            # Run recognition - the underlying recognizer uses 'apply()' for both cases
            # The underlying recognizer expects OCR results in the format: List[(box, (text, conf))]
            # If ocr_results is None, it will run OCR internally
            html = self.recognizer.apply(img_array, ocr_results)

            return {"html": html, "success": True, "error": None}

        except Exception as e:
            return {"html": None, "success": False, "error": str(e)}

    def _prepare_image(
        self, image: Union[str, Path, Image.Image, np.ndarray]
    ) -> np.ndarray:
        """
        Convert image to numpy array format.

        Args:
            image: Input image

        Returns:
            Numpy array (BGR format for OpenCV)
        """
        if isinstance(image, (str, Path)):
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
            return image

        else:
            raise TypeError(f"Unsupported image type: {type(image)}")

    def _format_ocr_results(self, ocr_results: List) -> List[Dict]:
        """
        Format OCR results for recognizer.

        Args:
            ocr_results: Raw OCR results from PaddleOCR

        Returns:
            Formatted OCR results
        """
        formatted = []
        for box, (text, conf) in ocr_results:
            formatted.append({"box": box, "text": text, "confidence": conf})
        return formatted

    def recognize_batch(
        self,
        images: List[Union[str, Path, Image.Image, np.ndarray]],
        ocr_results_list: Optional[List[List]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Recognize multiple tables.

        Args:
            images: List of table images
            ocr_results_list: Optional list of OCR results for each image

        Returns:
            List of recognition results
        """
        results = []

        for i, image in enumerate(images):
            ocr_results = None
            if ocr_results_list and i < len(ocr_results_list):
                ocr_results = ocr_results_list[i]

            result = self.recognize(image, ocr_results)
            results.append(result)

        return results

    def save_visualization(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        output_path: Union[str, Path],
        show_lines: bool = True,
        show_cells: bool = True,
    ):
        """
        Save visualization of detected table structure.

        Args:
            image: Table image
            output_path: Path to save visualization
            show_lines: Whether to show detected lines
            show_cells: Whether to show detected cells
        """
        # This would require implementing visualization in the recognizer
        # For now, just a placeholder
        pass
