"""Wired Table Recognition - Main recognizer class."""

import cv2
import numpy as np
from .utils import (
    detect_lines,
    infer_missing_borders,
    find_line_intersections,
    build_table_structure,
    map_ocr_to_cells,
    detect_merged_cells,
    generate_html_table,
)


def _load_default_ocr():
    """Lazy load SimplePaddleOCR when needed."""
    import sys
    import os

    # Add parent directory (WIP) to path so we can import paddle_torch as a package
    parent_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if parent_path not in sys.path:
        sys.path.insert(0, parent_path)

    from paddle_torch import SimplePaddleOCR

    return SimplePaddleOCR


class WiredTableRecognizer:
    """
    Recognizes wired tables (tables with visible borders) from images.

    This class detects table structure by:
    1. Detecting horizontal and vertical lines
    2. Finding line intersections
    3. Building table grid from intersections
    4. Mapping OCR text to cells
    5. Detecting merged cells
    6. Generating HTML table output
    """

    def __init__(
        self,
        h_threshold=150,
        h_min_length=200,
        v_threshold=150,
        v_min_length=30,
        v_min_spacing=30,
        v_min_length_threshold=25,
        merge_h_max_diff=5,
        merge_v_max_diff=2,
        line_threshold=10,
        intersection_tolerance=10,
        infer_borders=True,
        edge_margin=50,
        ocr_det_model_path=None,
        ocr_rec_model_path=None,
        ocr_char_dict_path=None,
        ocr_config_path=None,
        ocr_device="cpu",
    ):
        """
        Initialize the wired table recognizer.

        Args:
            h_threshold: Threshold for horizontal line detection
            h_min_length: Minimum horizontal line length in pixels
            v_threshold: Threshold for vertical line detection
            v_min_length: Minimum vertical line length in pixels
            v_min_spacing: Minimum spacing between vertical lines
            v_min_length_threshold: Minimum length for closely spaced vertical lines
            merge_h_max_diff: Maximum row difference for merging horizontal lines
            merge_v_max_diff: Maximum column difference for merging vertical lines
            line_threshold: Maximum vertical distance to consider text on same line
            intersection_tolerance: Fuzzy tolerance for line intersection detection (pixels)
            infer_borders: Whether to infer missing table edge borders from OCR
            edge_margin: Margin from image edge to consider as border (pixels)
            ocr_det_model_path: Path to OCR detection model (for built-in OCR)
            ocr_rec_model_path: Path to OCR recognition model (for built-in OCR)
            ocr_char_dict_path: Path to OCR character dictionary (for built-in OCR)
            ocr_config_path: Path to OCR config file (for built-in OCR)
            ocr_device: Device for OCR ("cpu" or "cuda")
        """
        self.h_threshold = h_threshold
        self.h_min_length = h_min_length
        self.v_threshold = v_threshold
        self.v_min_length = v_min_length
        self.v_min_spacing = v_min_spacing
        self.v_min_length_threshold = v_min_length_threshold
        self.merge_h_max_diff = merge_h_max_diff
        self.merge_v_max_diff = merge_v_max_diff
        self.line_threshold = line_threshold
        self.intersection_tolerance = intersection_tolerance
        self.infer_borders = infer_borders
        self.edge_margin = edge_margin

        # OCR configuration (lazy loaded when needed)
        self._ocr = None
        self.ocr_det_model_path = ocr_det_model_path
        self.ocr_rec_model_path = ocr_rec_model_path
        self.ocr_char_dict_path = ocr_char_dict_path
        self.ocr_config_path = ocr_config_path
        self.ocr_device = ocr_device

    def _get_ocr(self):
        """Get or initialize the OCR instance."""
        if self._ocr is None:
            SimplePaddleOCR = _load_default_ocr()

            # Use provided paths or defaults
            import os

            base_path = os.path.join(os.path.dirname(__file__), "..", "paddle_torch")

            det_model = self.ocr_det_model_path or os.path.join(
                base_path, "models", "Multilingual_PP-OCRv3_det_infer.pth"
            )
            rec_model = self.ocr_rec_model_path or os.path.join(
                base_path, "models", "en_PP-OCRv5_rec_infer.pth"
            )
            char_dict = self.ocr_char_dict_path or os.path.join(
                base_path, "dicts", "ppocrv5_en_dict.txt"
            )
            config = self.ocr_config_path or os.path.join(base_path, "config.yaml")

            self._ocr = SimplePaddleOCR(
                det_model_path=det_model,
                rec_model_path=rec_model,
                char_dict_path=char_dict,
                config_path=config,
                device=self.ocr_device,
            )

        return self._ocr

    def apply(self, img, ocr_results=None):
        """
        Apply wired table recognition to an image with optional OCR results.

        Args:
            img: Input image. Can be:
                 - numpy array (BGR format, as loaded by cv2.imread)
                 - string path to image file
            ocr_results: Optional list of OCR results. If None, will run OCR automatically.
                        Expected format: List of tuples (box, (text, confidence)) where:
                        - box: numpy array of shape (4, 2) containing 4 corner points
                               [[x1,y1], [x2,y2], [x3,y3], [x4,y4]] as float or int
                               Points should be in clockwise order starting from top-left
                        - text: string containing recognized text
                        - confidence: float between 0 and 1 indicating OCR confidence

                        Example:
                        [
                            (np.array([[10,20], [100,20], [100,50], [10,50]]), ("Hello", 0.95)),
                            (np.array([[10,60], [100,60], [100,90], [10,90]]), ("World", 0.92)),
                        ]

        Returns:
            String containing raw HTML table markup (without styling)
        """
        # Handle image input
        if isinstance(img, str):
            img = cv2.imread(img)

            if img is None:
                raise ValueError(f"Could not load image from path: {img}")

        # Run OCR if not provided
        if ocr_results is None:
            ocr = self._get_ocr()
            ocr_results = ocr.ocr(img, det=True, rec=True)

        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Step 1: Detect lines
        horizontal_lines, vertical_lines = detect_lines(
            gray,
            h_threshold=self.h_threshold,
            h_min_length=self.h_min_length,
            v_threshold=self.v_threshold,
            v_min_length=self.v_min_length,
            v_min_spacing=self.v_min_spacing,
            v_min_length_threshold=self.v_min_length_threshold,
            merge_h_max_diff=self.merge_h_max_diff,
            merge_v_max_diff=self.merge_v_max_diff,
        )

        # Step 1.5: Infer missing borders if enabled
        if self.infer_borders:
            print("🔍 TABLE INFER FUNCTION REACHED")
            horizontal_lines, vertical_lines = infer_missing_borders(
                gray,
                horizontal_lines,
                vertical_lines,
                ocr_results,
                edge_margin=self.edge_margin,
            )

        # Step 2: Find intersections with fuzzy tolerance
        intersections = find_line_intersections(
            horizontal_lines, vertical_lines, tolerance=self.intersection_tolerance
        )

        # Step 3: Build table structure
        table_cells, sorted_h_lines, sorted_v_lines = build_table_structure(
            horizontal_lines, vertical_lines, intersections
        )

        # Step 4: Map OCR to cells
        table_cells_with_text = map_ocr_to_cells(
            ocr_results, table_cells, line_threshold=self.line_threshold
        )

        # Step 5: Detect merged cells
        merged_regions = detect_merged_cells(
            table_cells_with_text, horizontal_lines, vertical_lines, intersections
        )

        # Step 6: Generate HTML
        html_output = generate_html_table(table_cells_with_text, merged_regions)

        return html_output
