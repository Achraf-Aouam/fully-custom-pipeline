"""
Layout Executor Module
Handles Layout Detection, Postprocessing, Relabeling, and Reading Order Analysis.
"""
import logging
from pathlib import Path
from typing import List, Dict, Any
import numpy as np

from configs.layout_config import LayoutConfig
from pipeline.modules import create_layout_detector
from pipeline.stages import (
    LayoutPostprocessor,
    LayoutRelabeler,
    ReadingOrderProcessor,
)
from pipeline.utils.logging_utils import PipelineLogger
from pipeline.utils.io_utils import save_json, save_image
from pipeline.utils.visualization import visualize_layout, visualize_reading_order

logger = logging.getLogger(__name__)

class LayoutExecutor:
    def __init__(
        self, 
        layout_config: LayoutConfig, 
        use_layout_relabeler: bool = False,
        logger=None
    ):
        self.config = layout_config
        self.use_layout_relabeler = use_layout_relabeler
        self.logger = logger or logging.getLogger(__name__)
        
        self._initialize_modules()

    def _initialize_modules(self):
        # Layout Detector
        try:
            self.layout_detector = create_layout_detector(self.config)
            detector_info = (
                f"{self.config.detector_type}"
                if self.config.detector_type == "rapid"
                else f"{self.config.detector_type} (backend: {self.config.backend})"
            )
            if self.config.detector_type == "rapid":
                detector_info += f" (model: {self.config.rapid_model_type}, engine: {self.config.rapid_engine})"
            self.logger.info(f"✓ Layout detector initialized ({detector_info})")
        except Exception as e:
            raise RuntimeError(f"Failed to initialize layout detector: {e}")

        # Layout Postprocessor
        self.layout_postprocessor = LayoutPostprocessor(
            merge_text_blocks=self.config.merge_text_blocks,
            text_merge_vertical_threshold=self.config.text_merge_vertical_threshold,
            text_merge_horizontal_overlap=self.config.text_merge_horizontal_overlap,
            merge_table_blocks=self.config.merge_table_blocks,
            table_merge_vertical_threshold=self.config.table_merge_vertical_threshold,
            table_merge_horizontal_overlap=self.config.table_merge_horizontal_overlap,
        )
        self.logger.info("✓ Layout postprocessor initialized")

        # Layout Relabeler
        if self.use_layout_relabeler:
            self.layout_relabeler = LayoutRelabeler()
            self.logger.info("✓ Layout relabeler initialized")
        else:
            self.layout_relabeler = None
            self.logger.info("⊘ Layout relabeler disabled")

        # Reading Order Processor
        self.reading_order_processor = ReadingOrderProcessor()
        self.logger.info("✓ Reading order processor initialized")

    def execute(
        self,
        image: np.ndarray,
        output_dir: Path,
        save_visualizations: bool = False,
        save_intermediates: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Execute the full layout pipeline: Detect -> Postprocess -> Relabel -> Reading Order.
        """
        
        # 1. Detection
        with PipelineLogger("Layout Detection", self.logger):
            detections = self.layout_detector.detect(image)
            self.logger.info(f"Detected {len(detections)} layout elements")

            if save_visualizations:
                vis_image = visualize_layout(image, detections, show_confidence=True)
                vis_path = output_dir / "03_layout_detection.png"
                save_image(vis_image, vis_path)
                self.logger.info(f"Saved layout visualization: {vis_path}")

            if save_intermediates:
                json_path = output_dir / "layout_detections.json"
                save_json({"detections": detections}, json_path)
                self.logger.info(f"Saved layout detections: {json_path}")

        # 2. Postprocessing
        with PipelineLogger("Layout Postprocessing", self.logger):
            original_count = len(detections)
            detections = self.layout_postprocessor.process(detections)
            merged_count = original_count - len(detections)

            if merged_count > 0:
                self.logger.info(f"Merged {merged_count} overlapping blocks")

        # 3. Relabeling
        if self.layout_relabeler:
            with PipelineLogger("Layout Relabeling", self.logger):
                detections = self.layout_relabeler.process(detections)

        # 4. Reading Order
        with PipelineLogger("Reading Order Analysis", self.logger):
            detections = self.reading_order_processor.process(detections)

            if save_visualizations:
                vis_image = visualize_reading_order(image, detections)
                vis_path = output_dir / "04_reading_order.png"
                save_image(vis_image, vis_path)
                self.logger.info(f"Saved reading order visualization: {vis_path}")

        return detections
