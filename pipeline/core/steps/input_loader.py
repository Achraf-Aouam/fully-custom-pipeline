"""
Input Loader Module
Handles loading of input files (Images/PDFs) for the pipeline.
"""
import logging
from pathlib import Path
from typing import Tuple, List
import numpy as np

# Import utils
from pipeline.utils.logging_utils import PipelineLogger
from pipeline.utils.io_utils import load_image, ensure_dir
from pipeline.utils.pdf_conversion import pdf_to_numpy_images

logger = logging.getLogger(__name__)

class InputLoader:
    def __init__(self, logger=None):
        self.logger = logger or logging.getLogger(__name__)

    def load_input(
        self, input_path: Path, output_dir: Path
    ) -> Tuple[List[np.ndarray], List[Path]]:
        """
        Load input from PDF or image file.

        Args:
            input_path: Path to input file
            output_dir: Output directory (for temp files like PDF images)

        Returns:
            Tuple of (list of images as numpy arrays, list of image paths)
        """
        with PipelineLogger("Input Loading", self.logger):
            if not input_path.exists():
                raise FileNotFoundError(f"Input file not found: {input_path}")

            suffix = input_path.suffix.lower()

            # Handle PDF
            if suffix == ".pdf":
                self.logger.info(f"Converting PDF to images: {input_path}")

                # Convert PDF to in-memory numpy arrays (no disk round-trip)
                images = pdf_to_numpy_images(input_path)

                self.logger.info(f"Converted PDF to {len(images)} images (in-memory)")

                # Create synthetic paths for page tracking
                image_paths = [
                    input_path.parent / f"{input_path.stem}_page_{i}.png"
                    for i in range(1, len(images) + 1)
                ]

                return images, image_paths

            # Handle image files
            elif suffix in [".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"]:
                self.logger.info(f"Loading image: {input_path}")

                image = load_image(str(input_path), "numpy")

                return [image], [input_path]

            else:
                raise ValueError(f"Unsupported file format: {suffix}")
