"""
VEHICLE Document Preset Configuration.

Optimized for French vehicle registration documents (Certificat d'immatriculation).
Extracts key vehicle information with regex-assisted detection.
"""

from configs.pipeline_config import PipelineConfig
from configs.layout_config import LayoutConfig
from configs.orientation_config import OrientationConfig
from configs.ocr_config import OCRConfig
from configs.table_config import TableConfig
from configs.markdown_config import MarkdownConfig
from configs.key_info_config import KeyInfoConfig
from configs.presets.high_quality import get_high_quality_config


def get_vehicle_document_config():
    """
    Get VEHICLE document preset configuration.

    Inherits from high_quality and overrides key_info settings
    for VEHICLE-specific extraction.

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
        # Specific keys to extract from VEHICLE documents
        extraction_keys=[
            "numero_de_chassis",
            "marque",
            "modele",
            "date_premiere_immatriculation",
            "numero_immatriculation",
            "titulaire",
        ],
        # Validation rules for each key
        validation_rules={
            "numero_de_chassis": "17-character alphanumeric VIN code (Vehicle Identification Number)",
            "marque": "Vehicle manufacturer/brand name (e.g., RENAULT, VOLKSWAGEN, TOYOTA)",
            "modele": "Vehicle model name",
            "date_premiere_immatriculation": "Date in DD/MM/YYYY format",
            "numero_immatriculation": "license plate number",
            "titulaire": "Owner/holder name",
        },
        # Regex patterns to find candidates
        regex_patterns={
            "numero_de_chassis": r"\b(?=[A-Za-z]{5}[A-Za-z0-9]{12}\b)(?=.*\d)[A-Za-z0-9]{17}\b",  # VIN pattern
            "date_premiere_immatriculation": r"\b\d{2}/\d{2}/\d{4}\b",  # DD/MM/YYYY
        },
        # Descriptions for regex candidates
        regex_descriptions={
            "numero_de_chassis": "Vehicle Identification Number (VIN) - 17 alphanumeric characters",
            "date_premiere_immatriculation": "Dates in DD/MM/YYYY format",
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
