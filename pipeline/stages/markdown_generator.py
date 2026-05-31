"""
Markdown Generator Component

Generates markdown content from the processed layout detections.
"""

from typing import List, Dict, Any


class MarkdownGenerator:
    """
    Component for generating markdown from layout detections.
    """

    def __init__(self):
        """Initialize the markdown generator."""
        pass

    def generate(self, detections: List[Dict[str, Any]]) -> str:
        """
        Process detections to generate markdown content.

        Args:
            detections: List of detection dictionaries with reading order

        Returns:
            Markdown content string
        """
        print(f"Generating markdown from {len(detections)} layout elements...")

        markdown_lines = []

        # Sort by sequence number to maintain reading order
        sorted_detections = sorted(
            detections, key=lambda x: x.get("sequence_number", 0)
        )

        for detection in sorted_detections:
            md_content = self._convert_detection_to_markdown(detection)
            if md_content:
                markdown_lines.append(md_content)
                markdown_lines.append("")  # Add empty line between elements

        markdown_content = "\n".join(markdown_lines)

        print(f"Generated markdown content ({len(markdown_content)} characters)")
        return markdown_content

    def _convert_detection_to_markdown(self, detection: Dict[str, Any]) -> str:
        """
        Convert a single detection to markdown format.

        Args:
            detection: Detection dictionary

        Returns:
            Markdown string for this detection
        """
        class_name = detection.get("class", "")

        if class_name == "title":
            # Convert titles to headers
            text = detection.get("text", "")
            if text:
                return f"# {text}"

        elif class_name == "plain text":
            # Plain text paragraphs
            text = detection.get("text", "")
            if text:
                return text

        elif class_name == "table":
            # Tables as HTML (markdown supports HTML)
            html = detection.get("html", "")
            if (
                html
                and html != "<table><tr><td>Error extracting table</td></tr></table>"
            ):
                return html
            else:
                return "<!-- Table extraction failed -->"

        elif class_name in ["figure_caption", "table_caption"]:
            # Captions in italics
            text = detection.get("text", "")
            if text:
                return f"*{text}*"

        elif class_name == "table_footnote":
            # Footnotes as smaller text
            text = detection.get("text", "")
            if text:
                return f"<small>{text}</small>"

        elif class_name == "figure":
            # Placeholder for figures
            bbox = detection.get("bbox", [])
            return f"<!-- Figure detected at bbox: {bbox} -->"

        else:
            # Other content as plain text
            text = detection.get("text", "")
            if text:
                return text

        return ""
