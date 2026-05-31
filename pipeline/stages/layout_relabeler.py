"""
Layout Relabeler Component

Handles relabeling of certain classes to treat them as plain text.
Based on the existing relabel.py logic.
"""

from typing import List, Dict, Any


class LayoutRelabeler:
    """
    Component for relabeling layout detections.
    """

    def __init__(self):
        """Initialize the layout relabeler."""
        # Classes to relabel as plain text
        self.relabel_mapping = {
            "abandon": "plain text",
            "isolate_formula": "plain text",
            "formula_caption": "plain text",
            "figure": "plain text",
        }

    def process(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Process layout detections to relabel certain classes.

        Args:
            detections: List of detection dictionaries

        Returns:
            List of relabeled detections
        """
        print(f"Relabeling {len(detections)} layout detections...")

        relabeled_detections = []
        relabel_count = 0

        for detection in detections:
            detection_copy = detection.copy()

            if detection_copy["class"] in self.relabel_mapping:
                original_class = detection_copy["class"]
                detection_copy["class"] = self.relabel_mapping[original_class]
                relabel_count += 1
                print(f"  Relabeled '{original_class}' to '{detection_copy['class']}'")

            relabeled_detections.append(detection_copy)

        print(f"Relabeled {relabel_count} detections")
        return relabeled_detections
