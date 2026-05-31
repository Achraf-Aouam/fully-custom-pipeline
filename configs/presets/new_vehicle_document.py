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


# ==================== FINETUNED MODEL PROMPTS ====================
# These are the exact prompts used to finetune the VEHICLE document model.
# Do not modify unless you're retraining the model.

VEHICLE_SYSTEM_PROMPT = """You are a document classification and data extraction assistant specialized in analyzing vehicle after-sales documents.

You must:

1. First classify the document into one of the defined categories
2. Extract only the fields relevant to that category
3. Look beyond small OCR typos (missing whitespaces, merged text, wrong characters)
4. Normalize dates to DD/MM/YYYY format
5. Return null for missing or unreadable fields
6. Output valid JSON in minified format"""

VEHICLE_USER_PROMPT_TEMPLATE = "\n".join(
    [
        "Analyze the following document and:",
        "",
        "1. Classify it into one of these categories:",
        "   - Accuse_reception: extract date, nom_client",
        "   - Bon_Picking: extract num_chassis, nom_client, date, num_commande",
        "   - Carte_grise: extract num_chassis, nom_proprietaire",
        "   - Diss: extract num_chassis, date, num_or",
        "   - Protocole: extract num_chassis, date, id_constat",
        "   - Facture: extract num_chassis, date, num_facture",
        "   - Lrh: extract num_chassis, date, nom_client",
        "   - Or: extract num_chassis, id_or, date, nom_client",
        "   - autre: no extraction (document doesn't fit other categories)",
        "",
        "2. Extract the relevant keys for that category",
        "",
        "**Validation rules:**",
        "- num_chassis: 17-character alphanumeric VIN",
        "- date: normalize to DD/MM/YYYY format",
        "- nom_client/nom_proprietaire: full name (may include title like Mr, Mme) or can be a company name",
        "- num_commande/num_or: format like OR25-05068 or 25-05068",
        "- id_or: numeric identifier",
        "- id_constat: 9-digit number",
        "- num_facture: format like AT25-34824",
        "",
        "**Output format:**",
        'Return valid JSON with "category" first, then extracted keys.',
        "Use null for missing/unreadable fields.",
        "",
        'Example: {"category":"Diss","num_chassis":"SAMPLEVIN00000001","date":"20/01/2025","num_or":"25-004879"}',
        "",
        "**Document content:**",
        "---",
        "{document_content}",
        "---",
    ]
)


def build_vehicle_user_prompt(document_content: str) -> str:
    """Build a user prompt for VEHICLE category classification and extraction.

    This is the exact prompt structure used during finetuning.
    """
    return VEHICLE_USER_PROMPT_TEMPLATE.replace("{document_content}", document_content)


def get_new_vehicle_document_config():
    """
    Get VEHICLE document preset configuration.

    Inherits from high_quality and overrides key_info settings
    for VEHICLE-specific extraction with finetuned model prompts.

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
        # Force exact prompts for finetuned model
        force_prompt={
            "system_prompt": VEHICLE_SYSTEM_PROMPT,
            "user_prompt_builder": build_vehicle_user_prompt,
            "user_prompt_template": VEHICLE_USER_PROMPT_TEMPLATE,
        },
        # Post-processing
        validate_json_output=True,
        clean_json_output=False,  # Finetuned model should output clean JSON
        fill_missing_with_null=False,  # Let the model decide what to return
        # Error handling
        max_retries=2,
        retry_with_simpler_prompt=False,  # Don't simplify - model expects exact format
        fallback_to_regex_only=False,
    )
    return config
