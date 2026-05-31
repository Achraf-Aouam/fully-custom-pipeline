"""
Layout Postprocessor Component

Handles merging of fragmented text and table blocks.
Based on the existing postprocess.py logic.
"""

from typing import List, Dict, Any, Optional

# Import bbox helpers from the package so module loading works in tests and apps.
from pipeline.utils.bbox_utils import calculate_overlap_area_in_bbox1_area_ratio


class LayoutPostprocessor:
    """
    Component for postprocessing layout detections to merge fragmented blocks.
    """

    def __init__(
        self,
        merge_text_blocks: bool = True,
        text_merge_vertical_threshold: int = 20,
        text_merge_horizontal_overlap: float = 0.5,
        merge_table_blocks: bool = True,
        table_merge_vertical_threshold: int = 30,
        table_merge_horizontal_overlap: float = 0.7,
    ):
        """
        Initialize the layout postprocessor.

        Args:
            merge_text_blocks: Whether to merge fragmented text blocks
            text_merge_vertical_threshold: Max vertical distance in pixels for text merging
            text_merge_horizontal_overlap: Min horizontal overlap ratio for text merging
            merge_table_blocks: Whether to merge fragmented table blocks
            table_merge_vertical_threshold: Max vertical distance in pixels for table merging
            table_merge_horizontal_overlap: Min horizontal overlap ratio for table merging
        """
        self.merge_text_blocks = merge_text_blocks
        self.text_merge_vertical_threshold = text_merge_vertical_threshold
        self.text_merge_horizontal_overlap = text_merge_horizontal_overlap
        self.merge_table_blocks = merge_table_blocks
        self.table_merge_vertical_threshold = table_merge_vertical_threshold
        self.table_merge_horizontal_overlap = table_merge_horizontal_overlap

    def process(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Process layout detections to merge fragmented blocks.

        Args:
            detections: List of detection dictionaries

        Returns:
            List of postprocessed detections with merged blocks
        """
        print(f"Postprocessing {len(detections)} layout detections...")

        # Separate different types of blocks
        text_blocks = [d for d in detections if d["class"] in ["plain text", "title"]]
        table_blocks = [d for d in detections if d["class"] == "table"]
        other_blocks = [
            d for d in detections if d["class"] not in ["plain text", "title", "table"]
        ]

        # Merge fragmented blocks (if enabled)
        if self.merge_text_blocks:
            merged_text_blocks = self._merge_text_spans(text_blocks)
        else:
            merged_text_blocks = text_blocks

        if self.merge_table_blocks:
            merged_table_blocks = self._merge_table_spans(table_blocks)
        else:
            merged_table_blocks = table_blocks

        # Remove overlapping plain text boxes (keep larger box)
        deduplicated_text_blocks = self._remove_overlapping_text_blocks(
            merged_text_blocks
        )

        # Combine all blocks
        postprocessed_detections = (
            deduplicated_text_blocks + merged_table_blocks + other_blocks
        )

        print(f"After postprocessing: {len(postprocessed_detections)} layout elements")
        return postprocessed_detections

    def _merge_text_spans(
        self, text_blocks: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Merges fragmented text blocks into single, coherent paragraphs.
        """
        if len(text_blocks) < 2:
            return text_blocks

        text_blocks.sort(key=lambda block: (block["bbox"][1], block["bbox"][0]))

        merged_blocks = []
        current_block = text_blocks[0]

        for next_block in text_blocks[1:]:
            # Check for vertical proximity and horizontal overlap
            vertical_distance = next_block["bbox"][1] - current_block["bbox"][3]
            horizontal_overlap = (
                calculate_overlap_area_in_bbox1_area_ratio(
                    current_block["bbox"], next_block["bbox"]
                )
                > self.text_merge_horizontal_overlap
            )

            if (
                vertical_distance < self.text_merge_vertical_threshold
                and horizontal_overlap
            ):
                # Merge blocks
                x0 = min(current_block["bbox"][0], next_block["bbox"][0])
                y0 = min(current_block["bbox"][1], next_block["bbox"][1])
                x1 = max(current_block["bbox"][2], next_block["bbox"][2])
                y1 = max(current_block["bbox"][3], next_block["bbox"][3])
                current_block["bbox"] = [x0, y0, x1, y1]
            else:
                merged_blocks.append(current_block)
                current_block = next_block

        merged_blocks.append(current_block)
        return merged_blocks

    def _remove_overlapping_text_blocks(
        self, text_blocks: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Remove overlapping plain text blocks, keeping the larger box.
        Uses overlap ratio threshold of 0.9 to detect when smaller box is contained.
        """
        if len(text_blocks) < 2:
            return text_blocks

        # Sort by area (largest first) for efficient processing
        text_blocks_sorted = sorted(
            text_blocks,
            key=lambda b: (b["bbox"][2] - b["bbox"][0]) * (b["bbox"][3] - b["bbox"][1]),
            reverse=True,
        )

        keep_blocks = []

        for i, block in enumerate(text_blocks_sorted):
            # Check if this block overlaps significantly with any kept block
            should_keep = True

            for kept_block in keep_blocks:
                # Calculate what percentage of the smaller box overlaps with the larger
                overlap_ratio = calculate_overlap_area_in_bbox1_area_ratio(
                    block["bbox"], kept_block["bbox"]
                )

                # If >= 90% of this box overlaps with a larger kept box, discard it
                if overlap_ratio >= 0.9:
                    should_keep = False
                    break

            if should_keep:
                keep_blocks.append(block)

        return keep_blocks

    def _calculate_iou(self, bbox1, bbox2):
        """Calculate IoU (Intersection over Union) between two bboxes."""
        x1_min, y1_min, x1_max, y1_max = bbox1
        x2_min, y2_min, x2_max, y2_max = bbox2

        # Calculate intersection
        x_left = max(x1_min, x2_min)
        y_top = max(y1_min, y2_min)
        x_right = min(x1_max, x2_max)
        y_bottom = min(y1_max, y2_max)

        if x_right < x_left or y_bottom < y_top:
            return 0.0

        intersection_area = (x_right - x_left) * (y_bottom - y_top)

        # Calculate union
        bbox1_area = (x1_max - x1_min) * (y1_max - y1_min)
        bbox2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = bbox1_area + bbox2_area - intersection_area

        return intersection_area / union_area if union_area > 0 else 0.0

    def _merge_table_spans(
        self, table_blocks: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Merges fragmented table detections into a single table block.
        """
        if len(table_blocks) < 2:
            return table_blocks

        table_blocks.sort(key=lambda block: (block["bbox"][1], block["bbox"][0]))

        merged_blocks = []
        current_block = table_blocks[0]

        for next_block in table_blocks[1:]:
            # Check for proximity and similar width
            vertical_distance = next_block["bbox"][1] - current_block["bbox"][3]
            width_ratio = (next_block["bbox"][2] - next_block["bbox"][0]) / (
                current_block["bbox"][2] - current_block["bbox"][0]
            )

            if vertical_distance < 5 and 0.95 < width_ratio < 1.05:
                # Merge blocks
                x0 = min(current_block["bbox"][0], next_block["bbox"][0])
                y0 = min(current_block["bbox"][1], next_block["bbox"][1])
                x1 = max(current_block["bbox"][2], next_block["bbox"][2])
                y1 = max(current_block["bbox"][3], next_block["bbox"][3])
                current_block["bbox"] = [x0, y0, x1, y1]
            else:
                merged_blocks.append(current_block)
                current_block = next_block

        merged_blocks.append(current_block)
        return merged_blocks
