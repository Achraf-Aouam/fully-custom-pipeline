"""
Reading Order Processor Component

Determines the reading order of layout blocks using the XY-Cut algorithm.
Based on the existing reading_order.py logic.
"""

import numpy as np
from typing import List, Dict, Any


class ReadingOrderProcessor:
    """
    Component for determining reading order of layout blocks.
    """

    def __init__(self):
        """Initialize the reading order processor."""
        pass

    def process(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Process layout detections to determine reading order.

        Args:
            detections: List of detection dictionaries

        Returns:
            List of detections with 'sequence_number' and 'sequence' fields added,
            sorted by reading order (both fields contain the same value for compatibility)
        """
        print(f"Determining reading order for {len(detections)} layout elements...")

        if not detections:
            return []

        boxes = np.array([d["bbox"] for d in detections])
        indices = np.arange(len(detections))

        ordered_indices = []
        self._recursive_xy_cut(boxes, indices, ordered_indices)

        ordered_detections = [detections[i] for i in ordered_indices]

        for i, detection in enumerate(ordered_detections):
            detection["sequence_number"] = i  # For backward compatibility
            detection["sequence"] = i  # For visualization and future use

        print(f"Reading order determined successfully")
        return ordered_detections

    def _projection_by_bboxes(self, boxes: np.array, axis: int) -> np.ndarray:
        """
        Obtain a projection histogram from a set of bounding boxes, output as per-pixel values.
        """
        assert axis in [0, 1]
        length = int(np.max(boxes[:, axis::2]))
        res = np.zeros(length, dtype=int)
        for start, end in boxes[:, axis::2]:
            start, end = int(start), int(end)
            if start < length and end <= length and start < end:
                res[start:end] += 1
        return res

    def _split_projection_profile(
        self, arr_values: np.array, min_value: float, min_gap: float
    ):
        """Split projection profile."""
        arr_index = np.where(arr_values > min_value)[0]
        if not len(arr_index):
            return None, None

        arr_diff = arr_index[1:] - arr_index[0:-1]
        arr_diff_index = np.where(arr_diff > min_gap)[0]
        arr_zero_intvl_start = arr_index[arr_diff_index]
        arr_zero_intvl_end = arr_index[arr_diff_index + 1]

        arr_start = np.insert(arr_zero_intvl_end, 0, arr_index[0])
        arr_end = np.append(arr_zero_intvl_start, arr_index[-1])
        arr_end += 1

        return arr_start, arr_end

    def _recursive_xy_cut(self, boxes: np.ndarray, indices: np.ndarray, res: list):
        """
        Recursively apply XY-Cut to a set of bounding boxes.
        """
        assert len(boxes) == len(indices)

        _indices = boxes[:, 1].argsort()
        y_sorted_boxes = boxes[_indices]
        y_sorted_indices = indices[_indices]

        y_projection = self._projection_by_bboxes(boxes=y_sorted_boxes, axis=1)
        pos_y = self._split_projection_profile(y_projection, 0, 1)
        if pos_y[0] is None:
            return

        arr_y0, arr_y1 = pos_y
        for r0, r1 in zip(arr_y0, arr_y1):
            _indices = (r0 <= y_sorted_boxes[:, 1]) & (y_sorted_boxes[:, 1] < r1)

            y_sorted_boxes_chunk = y_sorted_boxes[_indices]
            y_sorted_indices_chunk = y_sorted_indices[_indices]

            _indices = y_sorted_boxes_chunk[:, 0].argsort()
            x_sorted_boxes_chunk = y_sorted_boxes_chunk[_indices]
            x_sorted_indices_chunk = y_sorted_indices_chunk[_indices]

            x_projection = self._projection_by_bboxes(
                boxes=x_sorted_boxes_chunk, axis=0
            )
            pos_x = self._split_projection_profile(x_projection, 0, 1)
            if pos_x[0] is None:
                continue

            arr_x0, arr_x1 = pos_x
            if len(arr_x0) == 1:
                res.extend(x_sorted_indices_chunk)
                continue

            for c0, c1 in zip(arr_x0, arr_x1):
                _indices = (c0 <= x_sorted_boxes_chunk[:, 0]) & (
                    x_sorted_boxes_chunk[:, 0] < c1
                )
                self._recursive_xy_cut(
                    x_sorted_boxes_chunk[_indices],
                    x_sorted_indices_chunk[_indices],
                    res,
                )
