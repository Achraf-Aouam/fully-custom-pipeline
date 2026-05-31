"""
Image Processor Module
Handles image manipulations such as Page Orientation Correction and Table Rotation Correction.
"""
import logging
from pathlib import Path
from typing import Tuple, Dict, Any, Optional
import numpy as np

from configs.orientation_config import OrientationConfig
from pipeline.modules import OrientationDetector, TableOrientationDetector
from pipeline.utils.logging_utils import PipelineLogger
from pipeline.utils.io_utils import save_image

logger = logging.getLogger(__name__)

class ImageProcessor:
    def __init__(
        self, 
        orientation_config: OrientationConfig, 
        use_page_orientation: bool = True,
        use_table_rotation: bool = True,
        logger=None
    ):
        self.config = orientation_config
        self.use_page_orientation = use_page_orientation
        self.use_table_rotation = use_table_rotation
        self.logger = logger or logging.getLogger(__name__)
        
        self._initialize_modules()

    def _initialize_modules(self):
        # Page Orientation Detector
        if self.use_page_orientation:
            try:
                self.orientation_detector = OrientationDetector(self.config)
                self.logger.info("✓ Page orientation detector initialized")
            except Exception as e:
                self.logger.warning(f"Failed to initialize page orientation detector: {e}")
                self.orientation_detector = None
        else:
            self.orientation_detector = None

        # Table Rotation Detector
        if self.use_table_rotation:
            try:
                self.table_orientation_detector = TableOrientationDetector(self.config)
                self.logger.info("✓ Table rotation detector initialized")
            except Exception as e:
                self.logger.warning(f"Failed to initialize table rotation detector: {e}")
                self.table_orientation_detector = None
        else:
            self.table_orientation_detector = None

    def process_page_orientation(
        self, image: np.ndarray, output_dir: Path, save_visualizations: bool = False
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Step 2: Page orientation detection & correction."""
        if not self.orientation_detector:
             return image, {}

        with PipelineLogger("Page Orientation Correction", self.logger):
            try:
                # Detect orientation once (was previously called twice: detect + detect_and_correct)
                orientation, confidence = self.orientation_detector.detect(image)

                self.logger.info(
                    f"Detected orientation: {orientation}° (confidence: {confidence:.3f})"
                )

                # Apply correction directly using should_rotate + rotate_image
                if self.orientation_detector.should_rotate(orientation, confidence):
                    corrected_image = self.orientation_detector.rotate_image(image, orientation)
                else:
                    corrected_image = image

                # Save visualization if enabled
                if save_visualizations:
                    save_image(
                        corrected_image,
                        output_dir / "01_page_orientation_corrected.png",
                    )

                return corrected_image, {
                    "orientation": orientation,
                    "confidence": confidence,
                    "corrected": orientation != 0 and self.orientation_detector.should_rotate(orientation, confidence),
                }

            except Exception as e:
                self.logger.warning(f"Page orientation correction failed: {e}")
                return image, {"error": str(e)}

    def process_table_rotation(
        self, image: np.ndarray, output_dir: Path, save_visualizations: bool = False
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Step 3: Fine-grained table rotation correction.
        """
        if not self.table_orientation_detector:
            return image, {}

        with PipelineLogger("Table Rotation Correction", self.logger):
            try:
                # Detect rotation angle from full image
                detected_angle = self.table_orientation_detector.detect(image)

                self.logger.info(f"Detected rotation angle: {detected_angle:.2f}°")

                # Check if angle is significant enough to apply rotation
                if (
                    abs(detected_angle)
                    > self.config.table_rotation_angle_threshold
                ):
                    # Apply rotation to full page with expand
                    rotated_image = self.table_orientation_detector.rotate_image(
                        image, detected_angle
                    )

                    # Save visualization if enabled
                    if save_visualizations:
                        save_image(
                            rotated_image,
                            output_dir / "02_table_rotation_corrected.png",
                        )

                    self.logger.info(
                        f"Applied {detected_angle:.2f}° rotation to full page "
                        f"(expand={self.config.table_rotation_expand})"
                    )

                    return rotated_image, {
                        "angle": detected_angle,
                        "corrected": True,
                        "expand": self.config.table_rotation_expand,
                    }
                else:
                    self.logger.info(
                        f"Angle {detected_angle:.2f}° below threshold "
                        f"({self.config.table_rotation_angle_threshold}°), "
                        "skipping rotation"
                    )
                    return image, {
                        "angle": detected_angle,
                        "corrected": False,
                        "reason": "below_threshold",
                    }

            except Exception as e:
                self.logger.error(f"Table rotation failed: {e}", exc_info=True)
                return image, {"error": str(e)}
