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


# ==================== FINETUNED MODEL PROMPTS ====================
# These are the exact prompts used to finetune the ORDER document model.
# Do not modify unless you're retraining the model.

ORDER_SYSTEM_PROMPT = """You are a data extraction assistant specialized in analyzing documents and extracting structured information.

You must:
- Extract only explicitly stated information from the document
- Look beyond the small OCR typos if needed like missing whitespaces, merged text or wrong character
- you can make minute assumptions 
- Return null for missing or uncertain fields
- Validate extracted data according to provided rules (if any)
- Output valid JSON in minified format (no extra whitespace)
- Be accurate and precise in your extractions"""

ORDER_USER_PROMPT_TEMPLATE = "\n".join(
    [
        "Analyze the following document content and extract structured information.",
        "",
        "**Extract the following keys:**",
        '"sender", "numero_expedition", "date_expedition", "numero_commande", "date_commande", "reference_client", "code_client", "adresse_livraison"',
        "",
        "**Validation rules:**",
        " - sender: The company/entity sending/issuing the document (ALUMINIUM DU MAROC or similar). Look for company names in headers or stamps.",
        " - numero_expedition: Expedition/shipping number (N° Avis d'Expédition). Usually numeric with 4-12 digits, may include letter codes.",
        " - date_expedition: Date of expedition in YYYY-MM-DD format (convert from DD/MM/YY or DD/MM/YYYY French format)",
        " - numero_commande: Order/command number (N° COMMANDE). Usually digits with letter suffix like 25011886-MG.",
        " - date_commande: Order date in YYYY-MM-DD format (convert from DD/MM/YY or DD/MM/YYYY French format)",
        " - reference_client: Client reference code (VOS REFERENCES). Alphanumeric code.",
        " - code_client: Client code (CODE CLIENT). Usually 5 digits, sometimes with letters.",
        " - adresse_livraison: Delivery address (ADRESSE DE LIVRAISON). Include street, city, country.",
        "",
        "**Output format:**",
        "Return a valid JSON object with the extracted fields.",
        "Use minified format (no extra whitespace).",
        "",
        'Example: {"sender": "value or null", "numero_expedition": "value or null", "date_expedition": "value or null", "numero_commande": "value or null", "date_commande": "value or null", "reference_client": "value or null", "code_client": "value or null", "adresse_livraison": "value or null"}',
        "",
        "**Document content:**",
        "---",
        "{document_content}",
        "---",
    ]
)


def build_order_user_prompt(document_content: str) -> str:
    """Build a user prompt for ORDER document extraction.

    This is the exact prompt structure used during finetuning.
    """
    return ORDER_USER_PROMPT_TEMPLATE.replace("{document_content}", document_content)


def get_order_document2_codex_config():
    """
    Get order document preset configuration.

    Inherits from high_quality and overrides key_info settings
    for order-specific extraction with finetuned model prompts.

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
        extraction_keys=[
            "sender",
            "numero_expedition",
            "date_expedition",
            "numero_commande",
            "date_commande",
            "reference_client",
            "code_client",
            "adresse_livraison",
        ],
        validation_rules={
            "sender": "The company/entity sending/issuing the document (ALUMINIUM DU MAROC or similar). Look for company names in headers or stamps.",
            "numero_expedition": "Expedition/shipping number (N° Avis d'Expédition). Usually numeric with 4-12 digits, may include letter codes.",
            "date_expedition": "Date of expedition in YYYY-MM-DD format (convert from DD/MM/YY or DD/MM/YYYY French format).",
            "numero_commande": "Order/command number (N° COMMANDE). Usually digits with letter suffix like 25011886-MG.",
            "date_commande": "Order date in YYYY-MM-DD format (convert from DD/MM/YY or DD/MM/YYYY French format).",
            "reference_client": "Client reference code (VOS REFERENCES). Alphanumeric code.",
            "code_client": "Client code (CODE CLIENT). Usually 5 digits, sometimes with letters.",
            "adresse_livraison": "Delivery address (ADRESSE DE LIVRAISON). Include street, city, country.",
        },
        # Force exact prompts for finetuned model
        force_prompt={
            "system_prompt": ORDER_SYSTEM_PROMPT,
            "user_prompt_builder": build_order_user_prompt,
            "user_prompt_template": ORDER_USER_PROMPT_TEMPLATE,
        },
        # Post-processing
        validate_json_output=True,
        clean_json_output=True,
        fill_missing_with_null=True,
        # Error handling
        max_retries=2,
        retry_with_simpler_prompt=False,  # Don't simplify - model expects exact format
        fallback_to_regex_only=False,
    )
    return config
