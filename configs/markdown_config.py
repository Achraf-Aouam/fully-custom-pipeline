"""
Configuration for markdown generation module.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Literal
import json


@dataclass
class MarkdownConfig:
    """Markdown generation configuration."""

    # ==================== FORMATTING ====================
    title_format: str = "# {text}"
    """Markdown format for titles. {text} is replaced with actual text."""

    heading_format: str = "## {text}"
    """Markdown format for headings/subtitles."""

    paragraph_format: str = "{text}"
    """Markdown format for plain text paragraphs."""

    caption_format: str = "*{text}*"
    """Markdown format for figure/table captions."""

    footnote_format: str = "<small>{text}</small>"
    """Markdown format for footnotes."""

    figure_placeholder: str = "<!-- Figure detected at bbox: {bbox} -->"
    """Placeholder for figures (not yet implemented)."""

    # ==================== TABLE HANDLING ====================
    table_format: Literal["html", "markdown", "both"] = "html"
    """
    Output format for tables:
    'html': Keep as HTML (supports complex structures)
    'markdown': Convert to markdown tables (limited support)
    'both': Include both formats
    """

    table_error_placeholder: str = "<!-- Table extraction failed -->"
    """Placeholder when table extraction fails."""

    table_max_width: Optional[int] = None
    """Maximum table width in characters (for markdown format)."""

    # ==================== SPACING ====================
    element_spacing: int = 1
    """Number of blank lines between elements (0-3)."""

    paragraph_spacing: int = 1
    """Number of blank lines between paragraphs."""

    section_spacing: int = 2
    """Number of blank lines between major sections."""

    # ==================== TEXT PROCESSING ====================
    normalize_whitespace: bool = True
    """Normalize multiple spaces to single space."""

    remove_empty_lines: bool = True
    """Remove empty lines from OCR text."""

    fix_hyphenation: bool = False
    """Attempt to fix word hyphenation at line breaks."""

    join_fragmented_sentences: bool = False
    """Attempt to join sentences split across lines."""

    # ==================== METADATA ====================
    include_metadata: bool = False
    """Include document metadata at the beginning."""

    metadata_format: str = "yaml"  # "yaml", "json", or "comment"
    """Format for metadata if included."""

    # ==================== SPECIAL ELEMENTS ====================
    formula_format: str = "$${formula}$$"
    """Format for mathematical formulas."""

    formula_inline_format: str = "${formula}$"
    """Format for inline formulas."""

    # ==================== OUTPUT OPTIONS ====================
    output_encoding: str = "utf-8"
    """Text encoding for output file."""

    line_ending: Literal["LF", "CRLF", "native"] = "LF"
    """Line ending style: LF (\\n), CRLF (\\r\\n), or native (platform default)."""

    def validate(self) -> tuple[bool, list[str]]:
        """
        Validate configuration parameters.

        Returns:
            Tuple of (is_valid, error_messages)
        """
        errors = []

        # Validate spacing
        if not 0 <= self.element_spacing <= 5:
            errors.append("element_spacing must be between 0 and 5")

        if not 0 <= self.paragraph_spacing <= 5:
            errors.append("paragraph_spacing must be between 0 and 5")

        if not 0 <= self.section_spacing <= 5:
            errors.append("section_spacing must be between 0 and 5")

        # Validate table max width
        if self.table_max_width is not None and self.table_max_width < 10:
            errors.append("table_max_width must be >= 10 or None")

        # Validate metadata format
        if self.metadata_format not in ["yaml", "json", "comment"]:
            errors.append("metadata_format must be 'yaml', 'json', or 'comment'")

        return len(errors) == 0, errors

    def to_dict(self) -> dict:
        """Convert configuration to dictionary."""
        return {
            field_name: getattr(self, field_name)
            for field_name in self.__dataclass_fields__
        }

    def to_json(self, filepath: str):
        """Save configuration to JSON file."""
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, config_dict: dict) -> "MarkdownConfig":
        """Create configuration from dictionary."""
        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered_dict = {k: v for k, v in config_dict.items() if k in valid_fields}
        return cls(**filtered_dict)

    @classmethod
    def from_json(cls, filepath: str) -> "MarkdownConfig":
        """Load configuration from JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)
