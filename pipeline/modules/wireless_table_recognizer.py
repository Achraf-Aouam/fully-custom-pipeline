"""
Wireless Table Recognizer Module

Wrapper supporting both LORE and RapidTable models for borderless table recognition.
Model selection is controlled by config.wireless_model_type.
"""

import os
import sys
from typing import Union, Optional, List, Dict, Any
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
import logging

from configs.table_config import TableConfig

logger = logging.getLogger(__name__)


class WirelessTableRecognizer:
    """
    Wireless (borderless) table recognizer with model selection support.

    Supports two models:
    - LORE: Legacy deep learning model
    - RapidTable: New fast and accurate model (PPStructure, SLANet, UniTable)

    Model is selected via config.wireless_model_type ("lore" or "rapidtable").
    """

    def __init__(self, config: TableConfig):
        """
        Initialize wireless table recognizer.

        Args:
            config: TableConfig instance with model paths and parameters
        """
        self.config = config
        self.model_type = config.wireless_model_type.lower()

        if self.model_type == "rapidtable":
            self._init_rapidtable()
        elif self.model_type == "lore":
            self._init_lore()
        else:
            raise ValueError(
                f"Unknown wireless_model_type: {config.wireless_model_type}. "
                f"Must be 'lore' or 'rapidtable'"
            )

    def _init_rapidtable(self):
        """Initialize RapidTable recognizer."""
        try:
            from .rapidtable_recognizer import RapidTableRecognizer

            self.recognizer = RapidTableRecognizer(self.config)
            self.backend = "rapidtable"
            logger.info(
                f"✓ Wireless table recognizer initialized with RapidTable model: {self.config.rapidtable_model}"
            )

        except Exception as e:
            logger.error(f"Failed to initialize RapidTable recognizer: {e}")
            raise

    def _init_lore(self):
        """Initialize LORE recognizer."""
        try:
            from .wireless_table.package.main import (
                LinelessTableRecognition,
                LinelessTableInput,
            )

            # Build model path dictionary for LORE (detect + process models)
            model_path_dict = None
            if hasattr(self.config, "lore_detect_model_path") and hasattr(
                self.config, "lore_process_model_path"
            ):
                model_path_dict = {
                    "lore_detect": self.config.lore_detect_model_path,
                    "lore_process": self.config.lore_process_model_path,
                }

            # Initialize LORE recognizer
            lore_config = LinelessTableInput(
                model_type="lore",
                model_path=model_path_dict,
                use_cuda=(
                    self.config.lore_use_cuda
                    if hasattr(self.config, "lore_use_cuda")
                    else False
                ),
                device=(
                    self.config.lore_device
                    if hasattr(self.config, "lore_device")
                    else "cpu"
                ),
                backend=(
                    self.config.lore_backend
                    if hasattr(self.config, "lore_backend")
                    else "onnxruntime"
                ),
            )

            self.recognizer = LinelessTableRecognition(lore_config)
            self.backend = "lore"
            logger.info(
                f"✓ Wireless table recognizer initialized with LORE model (backend: {self.config.lore_backend})"
            )

        except Exception as e:
            logger.error(f"Failed to initialize LORE recognizer: {e}")
            raise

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
                - 'cell_bboxes': Detected cell bounding boxes
                - 'logic_points': Logical grid points
                - 'elapse': Processing time
        """
        if self.model_type == "rapidtable":
            return self._recognize_rapidtable(image, ocr_results)
        else:  # lore
            return self._recognize_lore(image, ocr_results)

    def _recognize_rapidtable(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        ocr_results: Optional[List] = None,
    ) -> Dict[str, Any]:
        """Recognize using RapidTable model."""
        try:
            return self.recognizer.recognize(image, ocr_results)
        except Exception as e:
            logger.error(f"RapidTable recognition failed: {e}", exc_info=True)
            return {
                "html": None,
                "success": False,
                "error": str(e),
                "cell_bboxes": None,
                "logic_points": None,
                "elapse": None,
            }

    def _recognize_lore(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        ocr_results: Optional[List] = None,
    ) -> Dict[str, Any]:
        """Recognize using LORE model."""
        try:
            # Prepare image
            img_array = self._prepare_image(image)

            # Format OCR results if provided
            if ocr_results is not None:
                formatted_ocr = self._format_ocr_results_lore(ocr_results)
            else:
                formatted_ocr = None

            # Run recognition
            result = self.recognizer(img_array, ocr_result=formatted_ocr)

            return {
                "html": result.pred_html,
                "success": result.pred_html is not None,
                "error": None if result.pred_html else "Recognition failed",
                "cell_bboxes": result.cell_bboxes,
                "logic_points": result.logic_points,
                "elapse": result.elapse,
            }

        except Exception as e:
            logger.error(f"LORE recognition failed: {e}", exc_info=True)
            return {
                "html": None,
                "success": False,
                "error": str(e),
                "cell_bboxes": None,
                "logic_points": None,
                "elapse": None,
            }

    def _prepare_image(
        self, image: Union[str, Path, Image.Image, np.ndarray]
    ) -> Union[str, np.ndarray]:
        """
        Prepare image for recognition.

        Args:
            image: Input image

        Returns:
            Image path (str) or numpy array
        """
        if isinstance(image, (str, Path)):
            return str(image)

        elif isinstance(image, Image.Image):
            # Convert to numpy array (RGB)
            return np.array(image.convert("RGB"))

        elif isinstance(image, np.ndarray):
            # Ensure RGB format
            if len(image.shape) == 2:
                # Grayscale to RGB
                return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            elif image.shape[2] == 4:
                # RGBA to RGB
                return cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
            elif image.shape[2] == 3:
                # Check if BGR (from OpenCV) and convert to RGB
                # LORE expects RGB format
                return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            return image

        else:
            raise TypeError(f"Unsupported image type: {type(image)}")

    def _format_ocr_results_lore(self, ocr_results: List) -> List:
        """
        Format OCR results for LORE recognizer.

        Args:
            ocr_results: Raw OCR results from PaddleOCR
                        Format: [(box, (text, confidence)), ...]

        Returns:
            Formatted OCR results for LORE
                        Format: [[box, text, confidence], ...]
        """
        formatted = []

        # Debug: Check the format of the first OCR result
        if ocr_results:
            logger.debug(f"DEBUG: First OCR result type: {type(ocr_results[0])}")
            if len(ocr_results[0]) >= 2:
                logger.debug(f"DEBUG: First box type: {type(ocr_results[0][0])}")
                logger.debug(f"DEBUG: First box value: {ocr_results[0][0]}")
                logger.debug(
                    f"DEBUG: First box shape: {ocr_results[0][0].shape if isinstance(ocr_results[0][0], np.ndarray) else 'not ndarray'}"
                )
                logger.debug(f"DEBUG: Second element type: {type(ocr_results[0][1])}")
                logger.debug(f"DEBUG: Second element value: {ocr_results[0][1]}")

        for idx, item in enumerate(ocr_results):
            try:
                box, (text, conf) = item

                # Convert box to list if numpy array
                if isinstance(box, np.ndarray):
                    # Check if box has correct shape
                    if box.ndim == 1:
                        # Box is flat array, need to reshape
                        if len(box) == 4:
                            # Format: [x1, y1, x2, y2] -> [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
                            x1, y1, x2, y2 = box
                            box = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
                        elif len(box) == 8:
                            # Format: [x1, y1, x2, y2, x3, y3, x4, y4] -> [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]
                            box = [[box[i], box[i + 1]] for i in range(0, 8, 2)]
                        else:
                            logger.warning(
                                f"OCR box {idx} has unexpected flat shape: {box.shape}, value: {box}"
                            )
                            continue
                    else:
                        box = box.tolist()

                formatted.append([box, text, str(conf)])
            except Exception as e:
                logger.error(f"Error formatting OCR result {idx}: {e}")
                logger.error(f"  Item type: {type(item)}")
                logger.error(f"  Item value: {item}")
                continue

        logger.debug(
            f"DEBUG: Formatted {len(formatted)} OCR results from {len(ocr_results)} inputs"
        )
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

    def recognize_structure_only(
        self, image: Union[str, Path, Image.Image, np.ndarray]
    ) -> Dict[str, Any]:
        """
        Recognize only table structure without OCR.
        Only available for LORE model.

        Args:
            image: Table image

        Returns:
            Dictionary with cell bounding boxes and logic points
        """
        if self.model_type != "lore":
            return {
                "success": False,
                "error": "Structure-only recognition only available for LORE model",
                "cell_bboxes": None,
                "logic_points": None,
                "elapse": None,
            }

        try:
            img_array = self._prepare_image(image)

            # Run recognition without OCR
            result = self.recognizer(img_array, need_ocr=False)

            return {
                "success": True,
                "cell_bboxes": result.cell_bboxes,
                "logic_points": result.logic_points,
                "elapse": result.elapse,
                "error": None,
            }

        except Exception as e:
            return {
                "success": False,
                "cell_bboxes": None,
                "logic_points": None,
                "elapse": None,
                "error": str(e),
            }
