"""
OCR Executor Module
Handles Region Cropping & OCR Processing (batched).
"""
import logging
from pathlib import Path
from typing import List, Dict, Any, Set
import numpy as np

from configs.ocr_config import OCRConfig
from pipeline.modules import RapidOCR
from pipeline.utils.logging_utils import PipelineLogger

logger = logging.getLogger(__name__)

# Layout classes that actually need OCR text recognition.
# "figure" contains images, not recognizable text.
OCR_RELEVANT_CLASSES: Set[str] = {
    "title", "plain text", "text", "abandon",
    "figure_caption", "table_caption", "table_footnote",
    "header", "footer", "reference", "equation",
    "isolate_formula", "embedding", "table",
}

class OCRExecutor:
    def __init__(self, ocr_config: OCRConfig, logger=None):
        self.config = ocr_config
        self.logger = logger or logging.getLogger(__name__)
        self._initialize_modules()

    def _initialize_modules(self):
        try:
            self.ocr_engine = RapidOCR(self.config)
            self.logger.info("✓ OCR engine initialized (RapidOCR)")
        except Exception as e:
            raise RuntimeError(f"Failed to initialize OCR engine: {e}")

    def execute(
        self,
        image: np.ndarray,
        detections: List[Dict[str, Any]],
        output_dir: Path
    ) -> List[Dict[str, Any]]:
        """
        Execute OCR processing on detections using crop-first strategy.
        """
        with PipelineLogger("OCR Processing", self.logger):
            self.logger.info(f"Processing {len(detections)} regions with batched OCR")
            return self._process_crop_first(image, detections)

    def _process_crop_first(self, image: np.ndarray, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        # Collect crops, filtering to OCR-relevant classes only
        all_crops = []
        crop_metadata = []

        for idx, detection in enumerate(detections):
            # Skip classes that don't need OCR (e.g. "table", "figure")
            det_class = detection.get("class", "").lower()
            if det_class and det_class not in OCR_RELEVANT_CLASSES:
                continue

            bbox = detection["bbox"]
            x1, y1, x2, y2 = map(int, bbox)
            
            # Padding
            pad_h = int((y2-y1)*0.0)
            pad_w = int((x2-x1)*0.0)
            
            # Safe crop
            h, w = image.shape[:2]
            y1 = max(0, y1-pad_h); y2 = min(h, y2+pad_h)
            x1 = max(0, x1-pad_w); x2 = min(w, x2+pad_w)

            if x2 <= x1 or y2 <= y1:
                continue

            crop = image[y1:y2, x1:x2]
            all_crops.append(crop)
            crop_metadata.append(idx)

        if not all_crops:
            return detections

        # Batch Detect
        batch_size = self.config.det_batch_size
        all_box_results = []
        
        for i in range(0, len(all_crops), batch_size):
            batch_crops = all_crops[i:i+batch_size]
            batch_boxes = self.ocr_engine.batch_detect(batch_crops)
            all_box_results.extend(batch_boxes)

        # Prepare for recognition (2-stage OCR)
        rec_crops = []
        rec_metadata = []

        for i, boxes in enumerate(all_box_results):
            det_idx = crop_metadata[i]
            crop = all_crops[i]
            
            if boxes is None: 
                continue

            for box in boxes:
                try:
                    line_crop = self.ocr_engine.get_rotate_crop_image(crop, box)
                    rec_crops.append(line_crop)
                    rec_metadata.append({"det_idx": det_idx, "box": box})
                except Exception:
                    pass

        # Batch Recognize
        rec_batch_size = self.config.rec_batch_size
        all_rec_results = []
        
        for i in range(0, len(rec_crops), rec_batch_size):
            batch = rec_crops[i:i+rec_batch_size]
            results = self.ocr_engine.recognize(batch)
            all_rec_results.extend(results)

        # Re-assemble results into detections
        from collections import defaultdict
        results_by_det = defaultdict(list)
        
        for i, (text, conf) in enumerate(all_rec_results):
            meta = rec_metadata[i]
            det_idx = meta["det_idx"]
            box = meta["box"]
            results_by_det[det_idx].append((box, (text, conf)))

        for det_idx, results in results_by_det.items():
            detections[det_idx]["ocr_results"] = results
            full_text = " ".join([r[1][0] for r in results])
            detections[det_idx]["text"] = full_text

        return detections
