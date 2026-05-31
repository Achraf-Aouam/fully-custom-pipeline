"""
order Document Preset Configuration.

Optimized for order documents.
Extracts key information with regex-assisted detection.
"""

from configs.pipeline_config import PipelineConfig
from configs.layout_config import LayoutConfig
from configs.orientation_config import OrientationConfig
from configs.ocr_config import OCRConfig
from configs.table_config import TableConfig
from configs.markdown_config import MarkdownConfig
from configs.key_info_config import KeyInfoConfig
from configs.presets.high_quality import get_high_quality_config


def get_order_document_config():
    """
    Get order document preset configuration.

    Inherits from high_quality and overrides key_info settings
    for order-specific extraction.

    Returns:
        Dictionary containing all configuration objects
    """

    config = get_high_quality_config()

    # Optimized OCR settings from benchmark
    # Batch 8 is optimal. Batch 16 can be faster but higher variance.
    config["ocr"].rec_batch_size = 8
    config["ocr"].rec_inference_workers = 1

    config["key_info"] = KeyInfoConfig(
        # LLM Settings
        thinking_mode=False,
        temperature=0.0,  # Very deterministic for document extraction
        max_tokens=2000,
        # Specific keys to extract from order documents
        extraction_keys=[
            "Numer_de_commande",
        ],
        # Validation rules for each key
        validation_rules={
            "NO_commande": "numero de commande is an 8 digit number that identifies the document it comes after No: for example when find 'No: 29287003' the response should be Numer_de_commande: 29287003"
        },
        # Regex patterns to find candidates
        regex_patterns={
            # "NO_commande": r"\b\d{6,}[\s-]*(ME|me|MG|mg)\b",
        },
        # Descriptions for regex candidates
        regex_descriptions={
            # "NO_commande": "Command number can be found as numero de commande or NO commande "
        },
        # Limit candidates per field
        regex_max_candidates_per_key=5,
        # Post-processing
        validate_json_output=True,
        clean_json_output=True,
        fill_missing_with_null=True,
        # Error handling
        max_retries=3,
        retry_with_simpler_prompt=True,
        fallback_to_regex_only=True,
    )
    return config
