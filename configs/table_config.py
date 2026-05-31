"""
Configuration for table recognition modules.
Covers classification, wired, wireless, and LLM-based methods.
"""

from dataclasses import dataclass
from typing import Literal, Optional, Dict
import json


@dataclass
class TableConfig:
    """Table recognition configuration."""

    # ==================== TABLE CLASSIFICATION ====================

    table_cls_model_path: str = (
        # "WIP/table_classification/openvino/PP-LCNet_x1_0_table_cls_fp32.xml"  # OpenVINO
        "models/table_cls/PP-LCNet_x1_0_table_cls.onnx"  # ONNX Runtime
    )
    table_cls_backend: str = "onnxruntime"  # "onnxruntime" or "openvino"
    """Inference backend for table classification:
    - 'onnxruntime': ONNX Runtime (default)
    - 'openvino': OpenVINO (faster)
    """
    table_cls_confidence_threshold: float = 0.7
    """Minimum confidence to trust classification result.
    If below threshold, use fallback method
    """

    table_cls_image_size: tuple = (224, 224)
    table_cls_normalize_mean: Optional[list] = None
    table_cls_normalize_std: Optional[list] = None

    # ==================== WIRED TABLE RECOGNITION ====================
    # Line detection
    wired_h_threshold: int = 150
    """Threshold for horizontal line detection (Hough Transform)"""

    wired_h_min_length: int = 200
    """Minimum horizontal line length in pixels"""

    wired_v_threshold: int = 100
    """Threshold for vertical line detection"""

    wired_v_min_length: int = 30
    """Minimum vertical line length in pixels"""

    wired_v_min_spacing: int = 30
    """Minimum spacing between vertical lines"""

    wired_v_min_length_threshold: int = 25
    """Minimum length for closely spaced vertical lines"""

    # Cell merging
    wired_merge_h_max_diff: int = 5
    """Maximum row difference for merging horizontal lines"""

    wired_merge_v_max_diff: int = 2
    """Maximum column difference for merging vertical lines"""

    wired_line_threshold: int = 10
    """Maximum vertical distance to consider text on same line"""

    # OCR integration for wired tables
    wired_use_external_ocr: bool = True
    """Use pipeline OCR results instead of internal OCR"""

    # ==================== WIRELESS TABLE RECOGNITION ====================

    # Model selection: "lore" (old model) or "rapidtable" (new model)
    wireless_model_type: str = "rapidtable"
    """Select wireless table recognition model:
    - 'lore': Legacy LORE model (deep learning based)
    - 'rapidtable': New RapidTable model (faster, more accurate)
    """

    # ==================== LORE MODEL SETTINGS (when wireless_model_type="lore") ====================
    lore_backend: str = "openvino"  # "onnxruntime" or "openvino"
    """Inference backend for wireless table (LORE):
    - 'onnxruntime': ONNX Runtime (default)
    - 'openvino': OpenVINO (faster for large models)
    """
    # # ONNX models (default)
    # lore_detect_model_path: str = (
    #     "models/wireless_table/lore/lore_detect.onnx"
    # )
    # lore_process_model_path: str = (
    #     "models/wireless_table/lore/lore_process.onnx"
    # )

    # OpenVINO models (uncomment to use)
    lore_detect_model_path: str = (
        "models/wireless_table/lore/openvino/lore_detect_fp32.xml"
    )
    lore_process_model_path: str = (
        "models/wireless_table/lore/openvino/lore_process_fp32.xml"
    )

    lore_use_cuda: bool = False
    lore_device: str = "cpu"

    # LORE preprocessing
    lore_input_size: tuple = (768, 768)
    lore_normalize_mean: Optional[list] = None
    lore_normalize_std: Optional[list] = None

    # OCR matching for LORE tables
    lore_need_ocr: bool = True
    lore_ocr_match_threshold: float = 0.5
    """IoU threshold for matching OCR to table cells"""

    # ==================== RAPIDTABLE MODEL SETTINGS (when wireless_model_type="rapidtable") ====================
    rapidtable_model: str = "ppstructure_en"
    """RapidTable model selection:
    - 'ppstructure_en': PPStructure English (recommended for English tables)
    - 'ppstructure_zh': PPStructure Chinese (recommended for Chinese tables)
    - 'slanet_plus': SLANet Plus (balanced performance)
    - 'unitable': UniTable (slower but more accurate)
    """

    rapidtable_backend: str = "onnxruntime"
    """Inference backend for RapidTable:
    - 'onnxruntime': ONNX Runtime (default, stable)
    - 'torch': PyTorch (requires torch installation)
    """

    rapidtable_use_cuda: bool = False
    """Enable CUDA acceleration for RapidTable (requires CUDA-capable GPU)"""

    rapidtable_model_dir: Optional[str] = None
    """Optional custom model directory path. If None, uses default models."""

    # ==================== LLM-BASED TABLE EXTRACTION ====================
    table_llm_model: str = "hf.co/unsloth/Qwen3-0.6B-GGUF:Q8_0"
    llm_thinking_mode: bool = False
    """Enable chain-of-thought reasoning in LLM prompts"""

    llm_temperature: float = 0.2
    llm_max_tokens: int = 2000
    llm_timeout: float = 60.0  # seconds

    llm_use_processed_ocr: bool = False
    """
    True: Use preprocessed table structure from OCR
    False: Use raw OCR results directly (more flexible)
    """

    # Legacy compatibility attribute (used by old table_extractor)
    table_use_processed_ocr: bool = False
    """Alias for llm_use_processed_ocr for backward compatibility"""

    llm_prompt_template: str = """You are an advanced data structuring agent. Your primary function is to transform raw, and potentially flawed, JSON data from an OCR process into a logically correct and well-structured HTML table.

You must assume the OCR process is imperfect. It often flattens complex table structures and introduces data alignment errors. Your task is to detect and correct these issues.

## General Reasoning Framework:

1.  **Analyze Header Semantics for Hierarchy:**
    - Examine the list of column headers for logical relationships. Look for a general or categorical header followed by more specific sub-component headers.
    - **Example Pattern:** A header like "Unit Price" followed by "Gross," "Discount," and "Net" suggests a parent-child hierarchy.

2.  **Reconstruct the Table Structure (`<thead>`):**
    - If you detect a hierarchy, create a multi-row table header (`<thead>`).
    - Use `colspan` on the identified parent headers to make them span their children.
    - Use `rowspan` on the non-hierarchical, standalone headers so they occupy the full height of the header section.

3.  **Validate and Realign Data Rows (`<tbody>`):**
    - After establishing the correct header structure, process each data row. The number of cells (`<td>`) in each row must match the number of columns in the lowest level of your new header.
    - Be a detective. Scrutinize the data in each row for anomalies that resulted from the incorrect OCR column mapping. Correct them based on logical consistency.

## Input Data:

{table_data}

## Task:

Apply the reasoning framework above to produce the most logically correct and well-structured HTML table from the given data. Output ONLY the final HTML table code.

Generate the HTML table now:"""

    # LLM preprocessing
    llm_preprocess_ocr: bool = True
    """Apply preprocessing to OCR before LLM (column detection, alignment)"""

    llm_ocr_padding: int = 24
    """Padding when cropping table for OCR"""

    llm_ocr_det_threshold: float = 0.5
    """Detection threshold for table OCR"""

    llm_ocr_unclip_ratio: float = 1.2
    """Unclip ratio for table OCR"""

    # ==================== FALLBACK & ERROR HANDLING ====================
    table_extraction_timeout: float = 30.0  # seconds per table
    table_retry_on_failure: bool = True
    table_max_retries: int = 2

    table_error_html: str = "<table><tr><td>Error extracting table</td></tr></table>"

    # ==================== TABLE POSTPROCESSING ====================
    table_validate_html: bool = True
    """Validate generated HTML structure"""

    table_clean_empty_cells: bool = True
    """Remove cells with no content"""

    table_normalize_whitespace: bool = True
    """Normalize whitespace in cell content"""

    # ==================== VISUALIZATION & DEBUG ====================
    save_table_crops: bool = True
    save_table_ocr_json: bool = True
    save_table_debug_images: bool = False
    """Save intermediate visualizations (line detection, cell boundaries, etc.)"""

    def __post_init__(self):
        """Set default values for list fields."""
        if self.table_cls_normalize_mean is None:
            self.table_cls_normalize_mean = [0.485, 0.456, 0.406]

        if self.table_cls_normalize_std is None:
            self.table_cls_normalize_std = [0.229, 0.224, 0.225]

        # Set default values for LORE
        if self.lore_normalize_mean is None:
            self.lore_normalize_mean = [0.408, 0.447, 0.470]

        if self.lore_normalize_std is None:
            self.lore_normalize_std = [0.289, 0.274, 0.278]

    def validate(self) -> tuple[bool, list[str]]:
        """
        Validate configuration parameters.

        Returns:
            Tuple of (is_valid, error_messages)
        """
        errors = []

        # Validate table classification
        if not 0.0 <= self.table_cls_confidence_threshold <= 1.0:
            errors.append("table_cls_confidence_threshold must be between 0.0 and 1.0")

        # Validate wired table parameters
        if self.wired_h_threshold < 0:
            errors.append("wired_h_threshold must be >= 0")

        if self.wired_h_min_length < 0:
            errors.append("wired_h_min_length must be >= 0")

        if self.wired_v_threshold < 0:
            errors.append("wired_v_threshold must be >= 0")

        if self.wired_v_min_length < 0:
            errors.append("wired_v_min_length must be >= 0")

        # Validate wireless table parameters
        if not 0.0 <= self.lore_ocr_match_threshold <= 1.0:
            errors.append("lore_ocr_match_threshold must be between 0.0 and 1.0")

        # Validate LLM parameters
        if not 0.0 <= self.llm_temperature <= 2.0:
            errors.append("llm_temperature must be between 0.0 and 2.0")

        if self.llm_max_tokens < 1:
            errors.append("llm_max_tokens must be >= 1")

        if self.llm_timeout <= 0:
            errors.append("llm_timeout must be > 0")

        if not 0.0 <= self.llm_ocr_det_threshold <= 1.0:
            errors.append("llm_ocr_det_threshold must be between 0.0 and 1.0")

        if self.llm_ocr_unclip_ratio < 1.0:
            errors.append("llm_ocr_unclip_ratio must be >= 1.0")

        # Validate extraction timeout
        if self.table_extraction_timeout <= 0:
            errors.append("table_extraction_timeout must be > 0")

        if self.table_max_retries < 0:
            errors.append("table_max_retries must be >= 0")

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
    def from_dict(cls, config_dict: dict) -> "TableConfig":
        """Create configuration from dictionary."""
        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered_dict = {k: v for k, v in config_dict.items() if k in valid_fields}
        return cls(**filtered_dict)

    @classmethod
    def from_json(cls, filepath: str) -> "TableConfig":
        """Load configuration from JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)
