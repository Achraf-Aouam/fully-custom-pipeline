"""
Table Recognition Manager

Orchestrates table recognition with multiple methods and intelligent routing.
Handles auto-selection, classification-based routing, fallbacks, and error recovery.
"""

import logging
from typing import Union, Optional, List, Dict, Any, Tuple
from pathlib import Path
import numpy as np
from PIL import Image
import time

from configs.pipeline_config import PipelineConfig
from configs.table_config import TableConfig

# Import existing table extractor for LLM-based fallback
from pipeline.modules.table_extractor import TableExtractor

logger = logging.getLogger(__name__)


class TableRecognitionManager:
    """
    Manages table recognition with multiple methods:
    - Wired table recognition (algorithm-based)
    - Wireless table recognition (LORE model)
    - LLM-based extraction (fallback)

    Provides intelligent routing based on classification and configuration.
    """

    def __init__(
        self,
        pipeline_config: PipelineConfig,
        table_config: TableConfig,
        table_classifier=None,
        wired_recognizer=None,
        wireless_recognizer=None,
        ocr_engine=None,
    ):
        """
        Initialize table recognition manager.

        Args:
            pipeline_config: Pipeline configuration
            table_config: Table configuration
            table_classifier: TableClassifier instance (optional)
            wired_recognizer: WiredTableRecognizer instance (optional)
            wireless_recognizer: WirelessTableRecognizer instance (optional)
            ocr_engine: OCR engine instance (optional)
        """
        self.pipeline_config = pipeline_config
        self.table_config = table_config

        # Store recognition engines
        self.table_classifier = table_classifier
        self.wired_recognizer = wired_recognizer
        self.wireless_recognizer = wireless_recognizer
        self.ocr_engine = ocr_engine

        # Initialize LLM-based extractor for fallback
        self.llm_extractor = None
        if self._should_use_llm():
            try:
                self.llm_extractor = TableExtractor(table_config)
            except Exception as e:
                logger.warning(f"Failed to initialize LLM extractor: {e}")

    def _should_use_llm(self) -> bool:
        """Check if LLM-based extraction is configured."""
        return (
            self.table_config.table_llm_model is not None
            or self.pipeline_config.table_fallback_method == "llm_based"
        )

    def recognize(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        ocr_results: Optional[List] = None,
        force_method: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Recognize table structure with intelligent routing.

        Args:
            image: Table image
            ocr_results: Optional pre-computed OCR results
            force_method: Force specific method ("wired", "wireless", "llm_based")

        Returns:
            Dictionary with:
                - 'html': HTML table string
                - 'success': Whether recognition succeeded
                - 'method_used': Which method was used
                - 'classification': Table classification if performed
                - 'attempts': List of attempted methods
                - 'error': Error message if all methods failed
                - 'classification_time': Time spent on classification (if applicable)
                - 'recognition_time': Time spent on recognition
                - 'total_time': Total time for the entire process
        """
        total_start = time.time()
        attempts = []
        classification_time = 0.0

        # If method is forced, use it directly
        if force_method:
            result = self._recognize_with_method(
                image, ocr_results, force_method, attempts
            )
            result["total_time"] = time.time() - total_start
            result["classification_time"] = 0.0
            return result

        # Determine method based on configuration and classification
        method, classification_time = self._determine_method(image, attempts)

        # Try primary method
        result = self._recognize_with_method(image, ocr_results, method, attempts)

        # If failed and fallback enabled, try fallback
        if not result["success"] and self.pipeline_config.table_extraction_fallback:
            fallback_method = self.pipeline_config.table_fallback_method

            if fallback_method != "none":
                # Print warning: switching to fallback
                logger.warning(
                    f"⚠️ Primary method '{method}' FAILED. "
                    f"Error: {result.get('error', 'Unknown error')}"
                )
                logger.warning(f"⚠️ Switching to FALLBACK method: {fallback_method}")

                result = self._recognize_with_method(
                    image, ocr_results, fallback_method, attempts
                )

                if result["success"]:
                    logger.info(f"✓ Fallback method '{fallback_method}' succeeded")
                else:
                    logger.error(
                        f"✗ Fallback method '{fallback_method}' also failed: {result.get('error', 'Unknown error')}"
                    )

        # Add timing information
        total_time = time.time() - total_start
        result["attempts"] = attempts
        result["classification_time"] = classification_time
        result["total_time"] = total_time

        return result

    def _determine_method(
        self, image: Union[str, Path, Image.Image, np.ndarray], attempts: List[Dict]
    ) -> Tuple[str, float]:
        """
        Determine which recognition method to use.

        Args:
            image: Table image
            attempts: List to track attempted methods

        Returns:
            Tuple of (method_name, classification_time_seconds)
        """
        # If classification is enabled, use it to determine method
        if self.pipeline_config.use_table_classification and self.table_classifier:
            # Print info: table classification is enabled
            logger.info("ℹ️ Table Classification: ENABLED")

            try:
                classification_start = time.time()
                label, confidence = self.table_classifier.classify(image)
                classification_time = time.time() - classification_start

                classification_info = {
                    "label": label,
                    "confidence": confidence,
                    "method": "classification",
                    "time": classification_time,
                }
                attempts.append(classification_info)

                # Print info: detected table class with timing
                logger.info(
                    f"ℹ️ Table Class Detected: {label.upper()} (confidence: {confidence:.2%}, time: {classification_time:.3f}s)"
                )

                # Route based on classification
                if label == "wired":
                    method = self.pipeline_config.wired_table_recognition_method
                    logger.info(
                        f"ℹ️ Routing to wired table recognition method: {method}"
                    )
                    return method, classification_time
                else:  # wireless
                    method = self.pipeline_config.wireless_table_recognition_method
                    logger.info(
                        f"ℹ️ Routing to wireless table recognition method: {method}"
                    )
                    return method, classification_time

            except Exception as e:
                logger.warning(f"⚠️ Table classification failed: {e}")
                # Fall through to use config default
        else:
            # Print info: table classification is disabled
            logger.info("ℹ️ Table Classification: DISABLED")

        # Use configured method when classification is off
        default_method = (
            self.pipeline_config.table_recognition_method_if_classification_off
        )
        logger.info(f"ℹ️ Using default table recognition method: {default_method}")
        return default_method, 0.0

    def _recognize_with_method(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        ocr_results: Optional[List],
        method: str,
        attempts: List[Dict],
    ) -> Dict[str, Any]:
        """
        Recognize table using specific method.

        Args:
            image: Table image
            ocr_results: OCR results
            method: Recognition method
            attempts: List to track attempts

        Returns:
            Recognition result dictionary
        """
        attempt_info = {"method": method, "success": False}

        try:
            if method == "auto":
                # Try methods in order: wired -> wireless -> llm
                for m in ["wired", "wireless", "llm_based"]:
                    result = self._execute_recognition(image, ocr_results, m)
                    if result["success"]:
                        result["method_used"] = m
                        attempt_info["success"] = True
                        attempt_info["final_method"] = m
                        attempt_info["recognition_time"] = result.get(
                            "recognition_time", 0.0
                        )
                        attempts.append(attempt_info)
                        return result

                # All methods failed
                attempt_info["error"] = "All methods failed"
                attempts.append(attempt_info)
                return {
                    "html": None,
                    "success": False,
                    "method_used": "auto",
                    "error": "All recognition methods failed",
                    "recognition_time": 0.0,
                }

            else:
                # Use specific method
                result = self._execute_recognition(image, ocr_results, method)
                result["method_used"] = method
                attempt_info["success"] = result["success"]
                attempt_info["recognition_time"] = result.get("recognition_time", 0.0)
                if not result["success"]:
                    attempt_info["error"] = result.get("error")
                attempts.append(attempt_info)
                return result

        except Exception as e:
            attempt_info["error"] = str(e)
            attempts.append(attempt_info)
            logger.error(f"Recognition with method '{method}' failed: {e}")
            return {
                "html": None,
                "success": False,
                "method_used": method,
                "error": str(e),
                "recognition_time": 0.0,
            }

    def _execute_recognition(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        ocr_results: Optional[List],
        method: str,
    ) -> Dict[str, Any]:
        """
        Execute recognition with specific method.

        Args:
            image: Table image
            ocr_results: OCR results
            method: Method to use

        Returns:
            Recognition result with 'recognition_time' field
        """
        if method == "wired":
            if not self.wired_recognizer:
                error_msg = "Wired recognizer not initialized"
                logger.error(f"⚠️ WIRED table recognition FAILED: {error_msg}")
                return {
                    "html": None,
                    "success": False,
                    "error": error_msg,
                    "recognition_time": 0.0,
                }

            print("🔧 TABLE WILL GO TO WIRED RECON")
            logger.info("→ Attempting WIRED table recognition...")
            try:
                recon_start = time.time()
                result = self.wired_recognizer.recognize(image, ocr_results)
                recon_time = time.time() - recon_start

                result["recognition_time"] = recon_time

                if not result.get("success", False):
                    error_msg = result.get("error", "Unknown error")
                    logger.warning(
                        f"⚠️ WIRED table recognition FAILED: {error_msg} (time: {recon_time:.3f}s)"
                    )
                else:
                    logger.info(
                        f"✓ WIRED table recognition succeeded (time: {recon_time:.3f}s)"
                    )
                return result
            except Exception as e:
                recon_time = (
                    time.time() - recon_start if "recon_start" in locals() else 0.0
                )
                logger.warning(
                    f"⚠️ WIRED table recognition FAILED with exception: {e} (time: {recon_time:.3f}s)"
                )
                return {
                    "html": None,
                    "success": False,
                    "error": str(e),
                    "recognition_time": recon_time,
                }

        elif method == "wireless":
            if not self.wireless_recognizer:
                error_msg = "Wireless recognizer not initialized"
                logger.error(f"⚠️ WIRELESS table recognition FAILED: {error_msg}")
                return {
                    "html": None,
                    "success": False,
                    "error": error_msg,
                    "recognition_time": 0.0,
                }

            logger.info("→ Attempting WIRELESS table recognition...")
            try:
                recon_start = time.time()
                result = self.wireless_recognizer.recognize(image, ocr_results)
                recon_time = time.time() - recon_start

                result["recognition_time"] = recon_time

                if not result.get("success", False):
                    error_msg = result.get("error", "Unknown error")
                    logger.warning(
                        f"⚠️ WIRELESS table recognition FAILED: {error_msg} (time: {recon_time:.3f}s)"
                    )
                else:
                    logger.info(
                        f"✓ WIRELESS table recognition succeeded (time: {recon_time:.3f}s)"
                    )
                return result
            except Exception as e:
                import traceback

                recon_time = (
                    time.time() - recon_start if "recon_start" in locals() else 0.0
                )
                logger.warning(
                    f"⚠️ WIRELESS table recognition FAILED with exception: {e} (time: {recon_time:.3f}s)"
                )
                logger.debug(f"Exception traceback:\n{traceback.format_exc()}")
                return {
                    "html": None,
                    "success": False,
                    "error": str(e),
                    "recognition_time": recon_time,
                }

        elif method == "llm_based":
            if not self.llm_extractor:
                error_msg = "LLM extractor not initialized"
                logger.error(f"⚠️ LLM-based table recognition FAILED: {error_msg}")
                return {
                    "html": None,
                    "success": False,
                    "error": error_msg,
                    "recognition_time": 0.0,
                }

            logger.info("→ Attempting LLM-based table extraction...")

            # LLM method requires OCR results
            if ocr_results is None or len(ocr_results) == 0:
                error_msg = "OCR results required for LLM method but not provided"
                logger.warning(f"⚠️ LLM-based table recognition FAILED: {error_msg}")
                return {
                    "html": None,
                    "success": False,
                    "error": error_msg,
                    "recognition_time": 0.0,
                }

            # Extract using LLM
            try:
                import tempfile
                import cv2
                from pathlib import Path

                recon_start = time.time()

                # Create temp directory for outputs
                with tempfile.TemporaryDirectory() as temp_dir:
                    temp_output = Path(temp_dir)

                    # Save image temporarily if it's not already a path
                    if isinstance(image, (np.ndarray, Image.Image)):
                        temp_image_path = temp_output / "table_temp.png"
                        if isinstance(image, Image.Image):
                            image.save(str(temp_image_path))
                        else:
                            cv2.imwrite(str(temp_image_path), image)
                    else:
                        temp_image_path = str(image)

                    # Create a fake detection for the full image
                    if isinstance(image, np.ndarray):
                        h, w = image.shape[:2]
                    elif isinstance(image, Image.Image):
                        w, h = image.size
                    else:
                        # If it's a path, load to get dimensions
                        img_temp = cv2.imread(str(image))
                        h, w = img_temp.shape[:2]

                    # Create detection with OCR results already attached
                    fake_detection = {
                        "class": "table",
                        "bbox": [0, 0, w, h],
                        "ocr_results": ocr_results,  # Pass the OCR results!
                    }

                    # Process through TableExtractor
                    # TableExtractor.process() will use the ocr_results from the detection
                    result_detections = self.llm_extractor.process(
                        str(temp_image_path), [fake_detection], temp_output
                    )

                    html = (
                        result_detections[0].get("html") if result_detections else None
                    )

                recon_time = time.time() - recon_start

                if html is None:
                    error_msg = "LLM extraction returned None"
                    logger.warning(
                        f"⚠️ LLM-based table recognition FAILED: {error_msg} (time: {recon_time:.3f}s)"
                    )
                    return {
                        "html": html,
                        "success": False,
                        "error": error_msg,
                        "recognition_time": recon_time,
                    }
                else:
                    logger.info(
                        f"✓ LLM-based table extraction succeeded (time: {recon_time:.3f}s)"
                    )
                    return {
                        "html": html,
                        "success": True,
                        "error": None,
                        "recognition_time": recon_time,
                    }
            except Exception as e:
                import traceback

                recon_time = (
                    time.time() - recon_start if "recon_start" in locals() else 0.0
                )
                logger.warning(
                    f"⚠️ LLM-based table recognition FAILED with exception: {e} (time: {recon_time:.3f}s)"
                )
                logger.debug(f"Exception traceback:\n{traceback.format_exc()}")
                return {
                    "html": None,
                    "success": False,
                    "error": str(e),
                    "recognition_time": recon_time,
                }

        else:
            error_msg = f"Unknown method: {method}"
            logger.error(f"⚠️ Table recognition FAILED: {error_msg}")
            return {
                "html": None,
                "success": False,
                "error": error_msg,
                "recognition_time": 0.0,
            }

    def recognize_batch(
        self,
        images: List[Union[str, Path, Image.Image, np.ndarray]],
        ocr_results_list: Optional[List[List]] = None,
        max_workers: int = 4,
    ) -> List[Dict[str, Any]]:
        """
        Recognize multiple tables in parallel.

        Args:
            images: List of table images
            ocr_results_list: Optional list of OCR results for each image
            max_workers: Maximum number of parallel workers

        Returns:
            List of recognition results
        """
        import concurrent.futures

        results = [None] * len(images)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_idx = {}

            for i, image in enumerate(images):
                ocr_results = None
                if ocr_results_list and i < len(ocr_results_list):
                    ocr_results = ocr_results_list[i]

                # Submit task
                future = executor.submit(self.recognize, image, ocr_results)
                future_to_idx[future] = i

            # Collect results as they complete
            for future in concurrent.futures.as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    logger.error(f"Table recognition failed for index {idx}: {e}")
                    results[idx] = {
                        "html": None,
                        "success": False,
                        "error": str(e),
                        "recognition_time": 0.0,
                    }

        return results

    def get_statistics(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Get statistics from batch recognition results.

        Args:
            results: List of recognition results

        Returns:
            Statistics dictionary
        """
        total = len(results)
        successful = sum(1 for r in results if r["success"])

        methods_used = {}
        for r in results:
            method = r.get("method_used", "unknown")
            methods_used[method] = methods_used.get(method, 0) + 1

        return {
            "total": total,
            "successful": successful,
            "failed": total - successful,
            "success_rate": successful / total if total > 0 else 0.0,
            "methods_used": methods_used,
        }
