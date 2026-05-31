"""
RapidTable Recognizer Module

Wrapper for WIP/rapidtable module providing fast table structure recognition.
For wireless/borderless tables using RapidTable models (PPStructure, SLANet, UniTable).
"""

import os
import sys
from typing import Union, Optional, List, Dict, Any, Tuple
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
import logging


from .rapid_table import RapidTable, RapidTableInput, ModelType, EngineType

from configs.table_config import TableConfig

logger = logging.getLogger(__name__)


class RapidTableRecognizer:
    """
    Wireless (borderless) table recognizer using RapidTable models.

    Supports multiple models:
    - PPStructure (English/Chinese)
    - SLANet Plus
    - UniTable

    Uses external OCR results from the pipeline for better integration.
    """

    def __init__(self, config: TableConfig):
        """
        Initialize RapidTable recognizer.

        Args:
            config: TableConfig instance with model paths and parameters
        """
        self.config = config

        # Map config model string to ModelType enum
        model_type_map = {
            "ppstructure_en": ModelType.PPSTRUCTURE_EN,
            "ppstructure_zh": ModelType.PPSTRUCTURE_ZH,
            "slanet_plus": ModelType.SLANETPLUS,
            "unitable": ModelType.UNITABLE,
        }

        model_type = model_type_map.get(
            config.rapidtable_model.lower(), ModelType.PPSTRUCTURE_EN
        )

        # Map config backend string to EngineType enum
        engine_type_map = {
            "onnxruntime": EngineType.ONNXRUNTIME,
            "torch": EngineType.TORCH,
        }

        engine_type = engine_type_map.get(
            config.rapidtable_backend.lower(), EngineType.ONNXRUNTIME
        )

        # Build engine configuration
        engine_cfg = {
            "use_cuda": config.rapidtable_use_cuda,
        }

        # Create RapidTable input configuration
        rapidtable_config = RapidTableInput(
            model_type=model_type,
            model_dir_or_path=config.rapidtable_model_dir,
            engine_type=engine_type,
            engine_cfg=engine_cfg,
            use_ocr=False,  # We'll provide external OCR results
            ocr_params={},
        )

        # Initialize RapidTable recognizer
        self.recognizer = RapidTable(rapidtable_config)

        logger.info(f"RapidTable recognizer initialized:")
        logger.info(f"  Model: {config.rapidtable_model}")
        logger.info(f"  Backend: {config.rapidtable_backend}")
        logger.info(f"  CUDA: {config.rapidtable_use_cuda}")

    def recognize(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        ocr_results: Optional[List] = None,
    ) -> Dict[str, Any]:
        """
        Recognize table structure from image.

        Args:
            image: Table image (path, PIL Image, or numpy array)
            ocr_results: Pre-computed OCR results from pipeline
                        Format: List of (box, (text, confidence))
                        where box is numpy array of shape (4, 2) or (8,)

        Returns:
            Dictionary with:
                - 'html': HTML table string
                - 'success': Whether recognition succeeded
                - 'error': Error message if failed
                - 'cell_bboxes': Detected cell bounding boxes
                - 'logic_points': Logical grid points
                - 'elapse': Processing time
        """
        try:
            # Prepare image
            img_array = self._prepare_image(image)

            # Format OCR results if provided
            formatted_ocr = None
            if ocr_results is not None and len(ocr_results) > 0:
                formatted_ocr = [self._format_ocr_results(ocr_results, img_array)]
                logger.debug(f"Formatted {len(ocr_results)} OCR results for RapidTable")
            else:
                logger.warning(
                    "No OCR results provided to RapidTable, table extraction may fail"
                )

            # Run recognition
            # RapidTable expects a list of images and optional list of OCR results
            result = self.recognizer(
                img_contents=[img_array], ocr_results=formatted_ocr, batch_size=1
            )

            # Extract results
            html = result.pred_htmls[0] if result.pred_htmls else None
            cell_bboxes = result.cell_bboxes[0] if result.cell_bboxes else None
            logic_points = result.logic_points[0] if result.logic_points else None

            success = html is not None and len(html) > 0

            return {
                "html": html,
                "success": success,
                "error": None if success else "Table recognition produced no result",
                "cell_bboxes": cell_bboxes,
                "logic_points": logic_points,
                "elapse": result.elapse,
            }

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

    def _prepare_image(
        self, image: Union[str, Path, Image.Image, np.ndarray]
    ) -> np.ndarray:
        """
        Prepare image for recognition.

        Args:
            image: Input image

        Returns:
            Numpy array in RGB format
        """
        if isinstance(image, (str, Path)):
            # Load image from path
            img = cv2.imread(str(image))
            if img is None:
                raise ValueError(f"Failed to load image from {image}")
            # Convert BGR to RGB
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        elif isinstance(image, Image.Image):
            # Convert PIL to numpy array (RGB)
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
                # Assume BGR (from OpenCV) and convert to RGB
                return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            return image

        else:
            raise TypeError(f"Unsupported image type: {type(image)}")

    def _format_ocr_results(
        self, ocr_results: List, img_array: np.ndarray
    ) -> Tuple[np.ndarray, Tuple[str, ...], Tuple[float, ...]]:
        """
        Format OCR results for RapidTable.

        RapidTable expects: Tuple[np.ndarray, Tuple[str], Tuple[float]]
        - boxes: np.ndarray of shape (N, 4, 2) with 4 corner points per box
        - texts: Tuple of strings
        - scores: Tuple of floats

        Our pipeline OCR format: List of (box, (text, confidence))
        - box: np.ndarray of shape (4, 2) or flat (8,)
        - text: str
        - confidence: float

        Args:
            ocr_results: Raw OCR results from pipeline
            img_array: Image array for validation

        Returns:
            Tuple of (boxes_array, texts_tuple, scores_tuple)
        """
        boxes = []
        texts = []
        scores = []

        for idx, item in enumerate(ocr_results):
            try:
                box, (text, conf) = item

                # Convert box to correct format
                if isinstance(box, np.ndarray):
                    # Check shape and reshape if needed
                    if box.ndim == 1:
                        # Flat array [x1, y1, x2, y2, x3, y3, x4, y4]
                        if len(box) == 8:
                            box = box.reshape(4, 2)
                        elif len(box) == 4:
                            # [x1, y1, x2, y2] -> [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
                            x1, y1, x2, y2 = box
                            box = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
                        else:
                            logger.warning(
                                f"OCR box {idx} has unexpected flat shape: {box.shape}"
                            )
                            continue
                    elif box.shape == (4, 2):
                        # Already correct format
                        pass
                    else:
                        logger.warning(
                            f"OCR box {idx} has unexpected shape: {box.shape}"
                        )
                        continue
                else:
                    # Try to convert to numpy array
                    box = np.array(box)
                    if box.shape != (4, 2):
                        logger.warning(
                            f"OCR box {idx} couldn't be converted to (4, 2) shape"
                        )
                        continue

                boxes.append(box)
                texts.append(text)
                scores.append(float(conf))

            except Exception as e:
                logger.warning(f"Error formatting OCR result {idx}: {e}")
                continue

        if len(boxes) == 0:
            logger.warning("No valid OCR boxes could be formatted for RapidTable")
            # Return empty results
            return (np.array([]).reshape(0, 4, 2), tuple(), tuple())

        # Stack boxes into single array
        boxes_array = np.array(boxes)  # Shape: (N, 4, 2)
        texts_tuple = tuple(texts)
        scores_tuple = tuple(scores)

        logger.debug(
            f"Formatted {len(boxes)} OCR results: "
            f"boxes shape={boxes_array.shape}, "
            f"texts={len(texts_tuple)}, "
            f"scores={len(scores_tuple)}"
        )

        return (boxes_array, texts_tuple, scores_tuple)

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

        if ocr_results_list is None:
            ocr_results_list = [[] for _ in images]  # type: ignore

        for image, ocr_results in zip(images, ocr_results_list):
            result = self.recognize(image, ocr_results if ocr_results else None)
            results.append(result)

        return results
