"""
Table Executor Module
Handles Table Classification and Recognition.
"""
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np

from configs.table_config import TableConfig
from configs.pipeline_config import PipelineConfig
from pipeline.modules import (
    TableClassifier,
    WiredTableRecognizer,
    WirelessTableRecognizer,
)
from pipeline.stages import TableRecognitionManager
from pipeline.utils.logging_utils import PipelineLogger

logger = logging.getLogger(__name__)

class TableExecutor:
    def __init__(
        self, 
        table_config: TableConfig, 
        pipeline_config: PipelineConfig,
        ocr_engine=None,
        logger=None
    ):
        self.config = table_config
        self.pipeline_config = pipeline_config
        self.ocr_engine = ocr_engine # Needed for table rec
        self.logger = logger or logging.getLogger(__name__)
        
        self._initialize_modules()

    def _initialize_modules(self):
        # Table Classifier
        if self.pipeline_config.use_table_classification:
            try:
                self.table_classifier = TableClassifier(self.config)
                self.logger.info("✓ Table classifier initialized")
            except Exception as e:
                self.logger.warning(f"Failed to initialize table classifier: {e}")
                self.table_classifier = None
        else:
            self.table_classifier = None
            self.logger.info("⊘ Table classification disabled")

        # Table Recognizers
        try:
            self.wired_table_recognizer = WiredTableRecognizer(self.config)
            self.logger.info("✓ Wired table recognizer initialized")

            self.wireless_table_recognizer = WirelessTableRecognizer(self.config)
            self.logger.info("✓ Wireless table recognizer initialized")

            # Table Recognition Manager
            self.table_recognition_manager = TableRecognitionManager(
                pipeline_config=self.pipeline_config,
                table_config=self.config,
                table_classifier=self.table_classifier,
                wired_recognizer=self.wired_table_recognizer,
                wireless_recognizer=self.wireless_table_recognizer,
                ocr_engine=self.ocr_engine,
            )
            self.logger.info("✓ Table recognition manager initialized")
        except Exception as e:
            self.logger.error(f"Failed to initialize table recognizers: {e}")
            raise

    def execute(
        self,
        image: np.ndarray,
        detections: List[Dict[str, Any]],
        output_dir: Path
    ) -> List[Dict[str, Any]]:
        """
        Execute table recognition pipeline using the Manager.
        
        Processes all table detections in the image using batch recognition.
        """
        table_detections = [d for d in detections if d.get("class") == "table"]

        if not table_detections:
            self.logger.info("No tables to process")
            return detections

        self.logger.info(f"Processing {len(table_detections)} tables in parallel")

        # Collect inputs for batch processing
        table_crops = []
        table_ocr_results = []

        for table_det in table_detections:
            bbox = table_det["bbox"]
            x1, y1, x2, y2 = map(int, bbox)
            # Ensure valid crop
            h, w = image.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            if x2 <= x1 or y2 <= y1:
                # Invalid crop, use empty image
                table_crop = np.zeros((10, 10, 3), dtype=np.uint8)
            else:
                table_crop = image[y1:y2, x1:x2]

            table_crops.append(table_crop)
            table_ocr_results.append(table_det.get("ocr_results", []))

        # Run batch recognition
        try:
            batch_results = self.table_recognition_manager.recognize_batch(
                images=table_crops, ocr_results_list=table_ocr_results
            )

            # Map results back to detections
            for idx, (table_det, recognition_result) in enumerate(
                zip(table_detections, batch_results), 1
            ):
                if recognition_result is None:
                    recognition_result = {
                        "html": None,
                        "success": False,
                        "error": "Batch processing failed for this item",
                        "recognition_time": 0.0,
                        "method_used": "unknown",
                    }

                # Store results in detection
                table_det["html"] = recognition_result.get("html", "")
                table_det["table_method"] = recognition_result.get(
                    "method_used", "unknown"
                )
                table_det["table_success"] = recognition_result.get(
                    "success", False
                )

                # Get timing information
                classification_time = recognition_result.get(
                    "classification_time", 0.0
                )
                recognition_time = recognition_result.get("recognition_time", 0.0)
                total_time = recognition_result.get("total_time", 0.0)
                method_used = recognition_result.get("method_used", "unknown")
                success = recognition_result.get("success", False)

                # Log detailed per-table timing
                timing_parts = []
                if classification_time > 0:
                    timing_parts.append(
                        f"classification: {classification_time:.3f}s"
                    )
                timing_parts.append(
                    f"{method_used} recognition: {recognition_time:.3f}s"
                )
                timing_parts.append(f"total: {total_time:.3f}s")

                timing_str = ", ".join(timing_parts)

                if success:
                    self.logger.info(
                        f"✓ Table {idx}/{len(table_detections)}: "
                        f"Method={method_used}, "
                        f"Success={success}, "
                        f"Timing=[{timing_str}]"
                    )
                else:
                    self.logger.warning(
                        f"✗ Table {idx}/{len(table_detections)} failed: "
                        f"{recognition_result.get('error', 'Unknown error')}"
                    )

        except Exception as e:
            self.logger.error(f"Batch table recognition failed: {e}", exc_info=True)
            # Fallback to error state for all tables
            for table_det in table_detections:
                table_det["html"] = (
                    "<table><tr><td>Error extracting table</td></tr></table>"
                )
                table_det["table_method"] = "error"
                table_det["table_success"] = False

        return detections
