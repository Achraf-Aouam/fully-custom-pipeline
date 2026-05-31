"""
Master pipeline configuration controlling overall flow and module usage.
"""

from dataclasses import dataclass, field
from typing import Optional, Literal
import json


@dataclass
class PipelineConfig:
    """Main pipeline flow and module control configuration."""

    # ==================== INPUT/OUTPUT ====================
    input_path: str = "input/"
    output_dir: str = "output/"
    save_intermediates: bool = True
    intermediate_format: Literal["json", "pickle"] = "json"
    save_visualizations: bool = True

    # ==================== MODULES ON/OFF ====================
    use_page_orientation_correction: bool = True
    use_layout_relabeler: bool = True
    use_table_rotation: bool = True
    """Enable table-based rotation correction (fine-grained angle detection).
    If enabled, detects rotation angle from full image and applies rotation 
    with expand before layout detection.
    """
    use_table_classification: bool = True
    use_key_info_extraction: bool = True

    # ==================== TABLE RECOGNITION STRATEGY ====================
    # When table classification is OFF
    table_recognition_method_if_classification_off: Literal[
        "auto",  # Try wired first, fallback to wireless, then LLM
        "wired",  # Force wired recognition
        "wireless",  # Force wireless recognition
        "llm_based",  # Force LLM-based extraction
    ] = "auto"

    # When table classification determines WIRED table
    wired_table_recognition_method: Literal[
        "wired",  # Use algorithm-based wired recognition
        "llm_based",  # Use LLM-based extraction
    ] = "wired"

    # When table classification determines WIRELESS table
    wireless_table_recognition_method: Literal[
        "wireless",  # Use LORE model-based recognition
        "llm_based",  # Use LLM-based extraction
    ] = "wireless"

    # Fallback strategy if primary method fails
    table_extraction_fallback: bool = True
    table_fallback_method: Literal["llm_based", "none"] = "llm_based"

    # ==================== PROCESSING OPTIONS ====================
    batch_processing: bool = False
    parallel_processing: bool = False
    max_workers: int = 4

    # Error handling
    continue_on_error: bool = True
    error_log_path: Optional[str] = "error_log.txt"

    # Memory management
    clear_intermediate_images: bool = False
    max_image_size: Optional[int] = None  # Max dimension in pixels

    # ==================== PDF HANDLING ====================
    pdf_dpi: int = 300
    pdf_format: str = "PNG"
    pdf_thread_count: int = 1

    # ==================== DEBUGGING ====================
    debug_mode: bool = False
    debug_save_all_steps: bool = False
    verbose_logging: bool = True

    def validate(self) -> tuple[bool, list[str]]:
        """
        Validate configuration parameters.

        Returns:
            Tuple of (is_valid, error_messages)
        """
        errors = []

        # Validate paths
        if not self.input_path:
            errors.append("input_path cannot be empty")

        if not self.output_dir:
            errors.append("output_dir cannot be empty")

        # Validate worker count
        if self.max_workers < 1:
            errors.append("max_workers must be >= 1")

        # Validate PDF settings
        if self.pdf_dpi < 72 or self.pdf_dpi > 600:
            errors.append("pdf_dpi should be between 72 and 600")

        if self.pdf_thread_count < 1:
            errors.append("pdf_thread_count must be >= 1")

        # Validate max image size
        if self.max_image_size is not None and self.max_image_size < 100:
            errors.append("max_image_size must be >= 100 pixels or None")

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
    def from_dict(cls, config_dict: dict) -> "PipelineConfig":
        """Create configuration from dictionary."""
        # Filter only valid fields
        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered_dict = {k: v for k, v in config_dict.items() if k in valid_fields}
        return cls(**filtered_dict)

    @classmethod
    def from_json(cls, filepath: str) -> "PipelineConfig":
        """Load configuration from JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)
