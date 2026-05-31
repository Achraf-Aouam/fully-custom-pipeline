"""
RapidOCR Module

Wrapper for new_pipeline/rapidocr OCR module providing text detection and recognition.
Replaces paddle_torch with RapidOCR while maintaining the same interface.
"""

import os
from typing import Union, List, Tuple, Optional, Dict, Any
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import logging

# Import rapidocr from the local package bundle.
from .rapidocr import (
    RapidOCR as RapidOCREngine,
    EngineType,
    ModelType,
    OCRVersion,
    LangDet,
    LangRec,
)
from .rapidocr.ch_ppocr_rec import TextRecInput
from .rapidocr.utils.process_img import get_rotate_crop_image

from configs.ocr_config import OCRConfig

logger = logging.getLogger(__name__)


class RapidOCR:
    """
    RapidOCR wrapper for text detection and recognition.

    Provides a clean interface to the rapidocr OCR system with
    comprehensive configuration support. Maintains same interface
    as the previous PaddleOCR class for drop-in replacement.
    """

    def __init__(self, config: OCRConfig):
        """
        Initialize RapidOCR.

        Args:
            config: OCRConfig instance with model paths and parameters
        """
        self.config = config
        logger.info("Initializing RapidOCR engine...")

        # Validate required paths
        self._validate_paths()

        # Map config to RapidOCR params
        params = self._build_params_dict()

        logger.info(f"RapidOCR Configuration:")
        logger.info(f"  Detection Engine: {config.det_engine_type}")
        logger.info(f"  Recognition Engine: {config.rec_engine_type}")
        logger.info(f"  Device: {config.device}")
        logger.info(
            f"  Detection model: {config.det_model_path or 'Auto-select based on config'}"
        )
        logger.info(
            f"  Recognition model: {config.rec_model_path or 'Auto-select based on config'}"
        )
        logger.info(
            f"  Dictionary: {config.char_dict_path or 'Auto-select based on config'}"
        )

        # Initialize RapidOCR engine
        self.ocr_engine = RapidOCREngine(params=params)

        # Direct access to detector and recognizer for batching
        self.detector = self.ocr_engine.text_det
        self.recognizer = self.ocr_engine.text_rec

        # Store batch sizes for easy access
        self.det_batch_size = config.det_batch_size

        self.rec_batch_size = config.rec_batch_size

        logger.info("RapidOCR engine initialized successfully")
        logger.info(f"  Detection batch size: {self.det_batch_size}")
        logger.info(f"  Recognition batch size: {self.rec_batch_size}")

    def _validate_paths(self):
        """Validate that all required model files exist (only for custom paths)."""
        paths_to_check = {
            "Detection model": self.config.det_model_path,
            "Recognition model": self.config.rec_model_path,
            "Character dictionary": self.config.char_dict_path,
        }

        missing = []
        for name, path in paths_to_check.items():
            # Skip validation for None paths (auto-select mode)
            if path is None:
                continue
            if not os.path.exists(path):
                missing.append(f"{name}: {path}")

        if missing:
            raise FileNotFoundError(
                f"Missing required OCR files:\n" + "\n".join(missing)
            )

    def _build_params_dict(self) -> Dict[str, Any]:
        """
        Build RapidOCR params dictionary from OCRConfig.
        Maps config fields to RapidOCR's dot-notation parameter keys.

        Returns:
            Dictionary of RapidOCR parameters
        """
        config = self.config

        # Map detection engine type
        if config.det_engine_type == "onnxruntime":
            det_engine = EngineType.ONNXRUNTIME
        elif config.det_engine_type == "openvino":
            det_engine = EngineType.OPENVINO
        else:
            det_engine = EngineType.ONNXRUNTIME

        # Map recognition engine type
        if config.rec_engine_type == "onnxruntime":
            rec_engine = EngineType.ONNXRUNTIME
        elif config.rec_engine_type == "openvino":
            rec_engine = EngineType.OPENVINO
        else:
            rec_engine = EngineType.ONNXRUNTIME

        # Map language types
        lang_det_map = {
            "ch": LangDet.CH,
            "en": LangDet.EN,
            "multi": LangDet.MULTI,
        }

        lang_rec_map = {
            "ch": LangRec.CH,
            "en": LangRec.EN,
            "arabic": LangRec.ARABIC,
            "chinese_cht": LangRec.CHINESE_CHT,
            "cyrillic": LangRec.CYRILLIC,
            "devanagari": LangRec.DEVANAGARI,
            "japan": LangRec.JAPAN,
            "korean": LangRec.KOREAN,
            "ka": LangRec.KA,
            "latin": LangRec.LATIN,
            "ta": LangRec.TA,
            "te": LangRec.TE,
            "eslav": LangRec.ESLAV,
            "th": LangRec.TH,
            "el": LangRec.EL,
        }

        # Map detection model type
        det_model_type = (
            ModelType.MOBILE if config.det_model_type == "mobile" else ModelType.SERVER
        )

        # Map recognition model type
        rec_model_type = (
            ModelType.MOBILE if config.rec_model_type == "mobile" else ModelType.SERVER
        )

        # Map detection OCR version
        det_ocr_version = (
            OCRVersion.PPOCRV5
            if config.det_ocr_version == "ppocrv5"
            else OCRVersion.PPOCRV4
        )

        # Map recognition OCR version
        rec_ocr_version = (
            OCRVersion.PPOCRV5
            if config.rec_ocr_version == "ppocrv5"
            else OCRVersion.PPOCRV4
        )

        params = {
            # Global settings
            "Global.use_det": True,
            "Global.use_cls": False,  # No classification needed
            "Global.use_rec": True,
            # Detection settings
            "Det.engine_type": det_engine,
            "Det.lang_type": lang_det_map.get(config.det_lang_type, LangDet.EN),
            "Det.model_type": det_model_type,
            "Det.ocr_version": det_ocr_version,
            "Det.model_path": config.det_model_path,
            "Det.limit_side_len": config.det_limit_side_len,
            "Det.limit_type": config.det_limit_type,
            "Det.thresh": config.det_thresh,
            "Det.box_thresh": config.det_box_thresh,
            "Det.max_candidates": config.det_max_candidates,
            "Det.unclip_ratio": config.det_unclip_ratio,
            "Det.use_dilation": config.det_use_dilation,
            "Det.score_mode": config.det_score_mode,
            # Recognition settings
            "Rec.engine_type": rec_engine,
            "Rec.lang_type": lang_rec_map.get(config.rec_lang_type, LangRec.EN),
            "Rec.model_type": rec_model_type,
            "Rec.ocr_version": rec_ocr_version,
            "Rec.model_path": config.rec_model_path,
            "Rec.rec_keys_path": config.char_dict_path,
            "Rec.rec_img_shape": list(config.rec_image_shape),
            "Rec.rec_batch_num": config.rec_batch_size,
            "Rec.rec_inference_workers": config.rec_inference_workers,
        }

        # Add GPU settings if CUDA
        # Check if either detection or recognition uses onnxruntime
        if config.device == "cuda" and (
            config.det_engine_type == "onnxruntime"
            or config.rec_engine_type == "onnxruntime"
        ):
            params["EngineConfig.onnxruntime.use_cuda"] = True
            logger.info("Enabled CUDA for ONNXRuntime")

        return params

    def batch_detect(
        self, images: List[Union[str, Path, np.ndarray, Image.Image]]
    ) -> List[Optional[np.ndarray]]:
        """
        Batch detection on multiple image crops.

        NOTE: RapidOCR detector processes sequentially (no native batch support),
        but we maintain this interface for compatibility with enhanced_core.

        Args:
            images: List of images to detect text in

        Returns:
            List of detected boxes for each image (or None if detection failed)
            Each box array has shape (N, 4, 2) representing N boxes with 4 corners
        """
        # Use ThreadPoolExecutor for parallel detection
        # This significantly improves CPU utilization for multiple crops
        import concurrent.futures

        # Determine number of workers based on batch size or CPU count
        # We don't want too many threads if the underlying engine is also threaded
        max_workers = min(len(images), self.det_batch_size, 8)

        if max_workers <= 1:
            # Sequential fallback for single image or small batch
            return [self._detect_single(img) for img in images]

        try:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=max_workers
            ) as executor:
                results = list(executor.map(self._detect_single, images))
            return results
        except Exception as e:
            logger.error(f"Parallel detection failed: {e}")
            # Fallback to sequential
            return [self._detect_single(img) for img in images]

    def _detect_single(
        self, image: Union[str, Path, np.ndarray, Image.Image]
    ) -> Optional[np.ndarray]:
        """
        Run detection on a single image. Helper for batch_detect.

        Args:
            image: Input image

        Returns:
            Numpy array of boxes or None
        """
        try:
            # Prepare image
            img_array = self._prepare_image(image)

            # Run detection
            det_result = self.detector(img_array)

            if det_result.boxes is not None and len(det_result.boxes) > 0:
                # Convert to numpy array format matching paddle_torch
                boxes = np.array([box for box in det_result.boxes])
                return boxes
            else:
                return None
        except Exception as e:
            logger.warning(f"Detection failed for image: {e}")
            return None

    def recognize(
        self, images: Union[np.ndarray, List[np.ndarray]]
    ) -> List[Tuple[str, float]]:
        """
        Recognize text from pre-cropped images using batch processing.

        This is the KEY optimization - processes all word crops in batches.

        Args:
            images: Single image or list of cropped text images

        Returns:
            List of (text, confidence) tuples
        """
        if not isinstance(images, list):
            images = [images]

        if len(images) == 0:
            return []

        try:
            # Use TextRecInput for batch processing
            rec_input = TextRecInput(img=images, return_word_box=False)
            rec_output = self.recognizer(rec_input)

            # Extract results
            if rec_output.txts is not None and rec_output.scores is not None:
                results = list(zip(rec_output.txts, rec_output.scores))
            else:
                # Fallback to empty results
                results = [("", 0.0) for _ in images]

            return results

        except Exception as e:
            logger.error(f"Batch recognition failed: {e}")
            # Return empty results for all images
            return [("", 0.0) for _ in images]

    def _prepare_image(
        self, image: Union[str, Path, np.ndarray, Image.Image]
    ) -> np.ndarray:
        """
        Convert input image to numpy array in RGB format (RapidOCR expects RGB).

        Args:
            image: Input image in various formats

        Returns:
            Numpy array in RGB format
        """
        if isinstance(image, (str, Path)):
            # Load from path
            img = cv2.imread(str(image))
            if img is None:
                raise ValueError(f"Failed to load image from: {image}")
            # Convert BGR to RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            return img

        elif isinstance(image, Image.Image):
            # Convert PIL to numpy (already RGB)
            img_rgb = np.array(image.convert("RGB"))
            return img_rgb

        elif isinstance(image, np.ndarray):
            # Check if BGR (from opencv) and convert to RGB
            if len(image.shape) == 3 and image.shape[2] == 3:
                # Assume it's BGR from opencv, convert to RGB
                # (RapidOCR expects RGB)
                img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                return img_rgb
            else:
                return image

        else:
            raise TypeError(
                f"Unsupported image type: {type(image)}. "
                "Expected str, Path, np.ndarray, or PIL.Image"
            )

    def get_active_parameters(self) -> Dict[str, Any]:
        """
        Get the active OCR parameters being used by the engine.

        Returns:
            Dictionary with detection and recognition parameters
        """
        return {
            "detection": {
                "det_limit_side_len": self.config.det_limit_side_len,
                "det_limit_type": self.config.det_limit_type,
                "det_thresh": self.config.det_thresh,
                "det_box_thresh": self.config.det_box_thresh,
                "det_max_candidates": self.config.det_max_candidates,
                "det_unclip_ratio": self.config.det_unclip_ratio,
                "det_use_dilation": self.config.det_use_dilation,
                "det_score_mode": self.config.det_score_mode,
                "det_batch_size": self.det_batch_size,
            },
            "recognition": {
                "rec_image_shape": self.config.rec_image_shape,
                "rec_batch_size": self.rec_batch_size,
            },
            "engine": {
                "det_engine_type": self.config.det_engine_type,
                "rec_engine_type": self.config.rec_engine_type,
                "device": self.config.device,
                "det_model_type": self.config.det_model_type,
                "rec_model_type": self.config.rec_model_type,
                "det_ocr_version": self.config.det_ocr_version,
                "rec_ocr_version": self.config.rec_ocr_version,
            },
        }

    # Additional methods for compatibility with enhanced_core expectations

    @property
    def ocr_engine(self):
        """Provide access to underlying engine for compatibility."""
        return self._ocr_engine

    @ocr_engine.setter
    def ocr_engine(self, value):
        """Set the underlying OCR engine."""
        self._ocr_engine = value

    def get_rotate_crop_image(self, img: np.ndarray, box: np.ndarray) -> np.ndarray:
        """
        Crop and rotate text box from image.
        Wrapper around RapidOCR's utility function.

        Args:
            img: Source image (RGB)
            box: Bounding box coordinates [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]

        Returns:
            Cropped and rotated image
        """
        return get_rotate_crop_image(img, box)
