"""Utilities for wired table recognition."""

from .line_detector import detect_lines, merge_nearby_lines, infer_missing_borders
from .intersection_detector import find_line_intersections
from .table_builder import build_table_structure
from .ocr_mapper import map_ocr_to_cells
from .merged_cell_detector import detect_merged_cells
from .html_generator import generate_html_table

__all__ = [
    "detect_lines",
    "merge_nearby_lines",
    "infer_missing_borders",
    "find_line_intersections",
    "build_table_structure",
    "map_ocr_to_cells",
    "detect_merged_cells",
    "generate_html_table",
]
