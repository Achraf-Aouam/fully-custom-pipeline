"""
Enhanced Pipeline Core
Main orchestrator for the document processing pipeline.
Delegates to specialized executors for each stage.
"""

import logging
import time
import numpy as np
import sys
from pathlib import Path
from typing import Union, List, Dict, Any, Optional

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Configs
from configs.config_loader import ConfigLoader
from configs.pipeline_config import PipelineConfig
from configs.layout_config import LayoutConfig
from configs.orientation_config import OrientationConfig
from configs.ocr_config import OCRConfig
from configs.table_config import TableConfig
from configs.markdown_config import MarkdownConfig
from configs.key_info_config import KeyInfoConfig

# Stages & Utils
from pipeline.stages import MarkdownGenerator, KeyInfoExtractor
from pipeline.utils.logging_utils import PipelineLogger, create_session_logger
from pipeline.utils.io_utils import ensure_dir, save_json

# Step Executors
from pipeline.core.steps.input_loader import InputLoader
from pipeline.core.steps.image_processor import ImageProcessor
from pipeline.core.steps.layout_executor import LayoutExecutor
from pipeline.core.steps.ocr_executor import OCRExecutor
from pipeline.core.steps.table_executor import TableExecutor

logger = logging.getLogger(__name__)


class EnhancedPipeline:
    """
    Enhanced document processing pipeline (Refactored).
    Orchestrates the processing flow by delegating to specialized executors.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the enhanced pipeline.
        Args:
            config: Dictionary with all configuration objects.
        """
        # Configs
        self.pipeline_config = config.get("pipeline", PipelineConfig())
        self.layout_config = config.get("layout", LayoutConfig())
        self.orientation_config = config.get("orientation", OrientationConfig())
        self.ocr_config = config.get("ocr", OCRConfig())
        self.table_config = config.get("table", TableConfig())
        self.markdown_config = config.get("markdown", MarkdownConfig())
        self.key_info_config = config.get("key_info", KeyInfoConfig())

        # Logger
        self.logger = create_session_logger(
            output_dir=self.pipeline_config.output_dir,
            level=(
                logging.DEBUG if self.pipeline_config.verbose_logging else logging.INFO
            ),
        )

        self._initialize_modules()
        self.logger.info("Enhanced Pipeline initialized successfully (Refactored)")

    def _initialize_modules(self):
        """Initialize all pipeline modules."""
        self.logger.info("Initializing pipeline modules...")

        # 1. IO Loader
        self.input_loader = InputLoader(self.logger)

        # 2. Image Processor (Orientation/Rotation)
        self.image_processor = ImageProcessor(
            self.orientation_config,
            use_page_orientation=self.pipeline_config.use_page_orientation_correction,
            use_table_rotation=self.pipeline_config.use_table_rotation,
            logger=self.logger,
        )

        # 3. Layout Executor
        self.layout_executor = LayoutExecutor(
            self.layout_config,
            use_layout_relabeler=self.pipeline_config.use_layout_relabeler,
            logger=self.logger,
        )

        # 4. OCR Executor
        self.ocr_executor = OCRExecutor(self.ocr_config, logger=self.logger)

        # 5. Table Executor
        self.table_executor = TableExecutor(
            self.table_config,
            self.pipeline_config,
            ocr_engine=self.ocr_executor.ocr_engine,  # Share OCR engine
            logger=self.logger,
        )

        # 6. Markdown Generator
        self.markdown_generator = MarkdownGenerator()
        self.logger.info("✓ Markdown generator initialized")

        # 7. Key Info Extractor
        if self.pipeline_config.use_key_info_extraction:
            try:
                self.key_info_extractor = KeyInfoExtractor(self.key_info_config)
                self.logger.info("✓ Key info extractor initialized")
            except Exception as e:
                self.logger.warning(f"Failed to initialize key info extractor: {e}")
                self.key_info_extractor = None
        else:
            self.key_info_extractor = None
            self.logger.info("⊘ Key info extraction disabled")

    def process_document(
        self,
        input_path: Union[str, Path],
        output_dir: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """
        Process a document through the complete pipeline.
        """
        input_path = Path(input_path)
        output_dir = (
            Path(output_dir) if output_dir else Path(self.pipeline_config.output_dir)
        )
        ensure_dir(output_dir)

        with PipelineLogger("Document Processing", self.logger):
            try:
                # Step 1: Load input
                images, image_paths = self.input_loader.load_input(
                    input_path, output_dir
                )

                # Process pages
                page_results = []
                all_markdown_content = []

                for idx, (image, img_path) in enumerate(zip(images, image_paths)):
                    self.logger.info(
                        f"\n{'='*80}\nProcessing Page {idx + 1}/{len(images)}\n{'='*80}"
                    )

                    page_result = self._process_single_page(
                        image, img_path, idx + 1, output_dir
                    )
                    page_results.append(page_result)

                    if page_result.get("success") and page_result.get("markdown"):
                        all_markdown_content.append(page_result["markdown"])

                # Combine Markdown
                combined_markdown = "\n\n---\n\n".join(all_markdown_content)

                # Extracts Key Info
                key_info = self._extract_key_info(combined_markdown)

                # Final Results
                results = {
                    "success": True,
                    "input_path": str(input_path),
                    "output_dir": str(output_dir),
                    "num_pages": len(images),
                    "markdown": combined_markdown,
                    "key_info": key_info,
                    "pages": page_results,
                    "metadata": {
                        "pipeline_version": "2.0.0-refactored",
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    },
                    "errors": [],
                }

                # Save results (JSON)
                try:
                    save_json(results, output_dir / "pipeline_results.json")
                    
                    # Also save separate key_info.json for backward compatibility/ease of use
                    if key_info:
                        save_json(key_info, output_dir / "key_info.json")
                        
                except Exception as e:
                    self.logger.error(f"Failed to save results json: {e}")

                self.logger.info(
                    f"\n{'='*80}\nDocument processing completed\nResults saved to: {output_dir}\n{'='*80}\n"
                )
                return results

            except Exception as e:
                self.logger.error(f"Document processing failed: {e}", exc_info=True)
                return {
                    "success": False,
                    "error": str(e),
                    "input_path": str(input_path),
                }

    def _process_single_page(
        self,
        image: np.ndarray,
        image_path: Path,
        page_number: int,
        output_dir: Path,
    ) -> Dict[str, Any]:
        """Process a single page."""
        page_output_dir = output_dir / f"page_{page_number}"
        ensure_dir(page_output_dir)

        result = {
            "page_number": page_number,
            "image_path": str(image_path),
            "success": False,
        }

        try:
            # 1. Orientation Correction
            image, orient_info = self.image_processor.process_page_orientation(
                image, page_output_dir, self.pipeline_config.save_visualizations
            )
            result["orientation"] = orient_info

            # 2. Table Rotation
            image, rot_info = self.image_processor.process_table_rotation(
                image, page_output_dir, self.pipeline_config.save_visualizations
            )
            result["table_rotation"] = rot_info

            # 3. Layout Detection & Order
            detections = self.layout_executor.execute(
                image,
                page_output_dir,
                self.pipeline_config.save_visualizations,
                self.pipeline_config.save_intermediates,
            )
            result["num_detections"] = len(detections)

            # 4. OCR
            detections = self.ocr_executor.execute(image, detections, page_output_dir)

            # 5. Table Recognition
            detections = self.table_executor.execute(image, detections, page_output_dir)

            # 6. Markdown
            markdown_content = self.markdown_generator.generate(detections)
            result["markdown"] = markdown_content

            # Save Page Detections
            if self.pipeline_config.save_intermediates:
                save_json(
                    {"detections": detections},
                    page_output_dir / "detections_final.json",
                )

            result["success"] = True
            return result

        except Exception as e:
            self.logger.error(f"Page {page_number} failed: {e}", exc_info=True)
            result["error"] = str(e)
            return result

    def _extract_key_info(self, markdown: str):
        """Extract key info if enabled."""
        if not self.key_info_extractor or not markdown:
            return None

        with PipelineLogger("Key Information Extraction", self.logger):
            try:
                self.logger.info(f"Starting KIE on {len(markdown)} chars")
                key_info = self.key_info_extractor.process(markdown)
                if key_info:
                    self.logger.info(f"Extracted: {list(key_info.keys())}")
                return key_info
            except Exception as e:
                self.logger.error(f"KIE failed: {e}", exc_info=True)
                return None
