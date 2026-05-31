"""
INVOICE Document Preset Configuration.

Optimized for INVOICE business documents (invoices, purchase orders, delivery notes).
Extracts key document information with structured prompts.
"""

from configs.pipeline_config import PipelineConfig
from configs.layout_config import LayoutConfig
from configs.orientation_config import OrientationConfig
from configs.ocr_config import OCRConfig
from configs.table_config import TableConfig
from configs.markdown_config import MarkdownConfig
from configs.key_info_config import KeyInfoConfig
from configs.presets.high_quality import get_high_quality_config


# ==================== INVOICE DOCUMENT PROMPTS ====================

INVOICE_SYSTEM_PROMPT = """You are a document data extraction assistant specialized in analyzing business documents (invoices, purchase orders, delivery notes).

You must:
1. Extract the specified fields accurately
2. Look beyond small OCR typos (missing whitespaces, merged text, wrong characters)
3. Normalize dates to YYYY-MM-DD format
4. Return null for missing or unreadable fields
5. Output valid JSON in minified format"""

INVOICE_USER_PROMPT_TEMPLATE = "\n".join(
    [
        "Analyze the following document content and extract structured information.",
        "",
        "**Extract the following keys:**",
        '"date", "recipient", "sender", "document_id", "total_ht", "total_tax", "total_ttc"',
        "",
        "**Validation rules:**",
        " - date: Document date in YYYY-MM-DD format (convert from any format: DD/MM/YYYY, month names in French/English, etc.)",
        " - recipient: The company/person receiving the document (client, destinataire). Common: ACME RETAIL, EXAMPLE SARL",
        " - sender: The company/person sending the document (fournisseur, émetteur). Look for company names with suffixes like S.A., S.A.R.L.",
        " - document_id: Document reference number (N° Facture, N° BC, N° BL, Référence). Can have prefixes: F, FA, FAC, BC, BCF, BL, REF, etc.",
        " - total_ht: Total amount before tax (Hors Taxes, HT). Numeric value only, handle both dot and comma decimals",
        " - total_tax: Tax amount (TVA, Taxe). Numeric value only. Usually 7%, 10%, 14%, or 20% of total_ht",
        " - total_ttc: Total amount with tax (Toutes Taxes Comprises, TTC). Numeric value only. Should equal total_ht + total_tax",
        "",
        "**Output format:**",
        "Return a valid JSON object with the extracted fields.",
        "Use minified format (no extra whitespace).",
        "",
        'Example: {"date": "value or null", "recipient": "value or null", "sender": "value or null", "document_id": "value or null", "total_ht": value_or_null, "total_tax": value_or_null, "total_ttc": value_or_null}',
        "",
        "**Document content:**",
        "---",
        "{document_content}",
        "---",
    ]
)


def build_invoice_user_prompt(document_content: str) -> str:
    """Build a user prompt for INVOICE document extraction.

    This is the exact prompt structure for INVOICE documents.
    """
    return INVOICE_USER_PROMPT_TEMPLATE.replace("{document_content}", document_content)


def get_invoice_document_config():
    """
    Get INVOICE document preset configuration.

    Inherits from high_quality and overrides key_info settings
    for INVOICE-specific extraction with structured prompts.

    Returns:
        Dictionary containing all configuration objects
    """

    config = get_high_quality_config()

    config["key_info"] = KeyInfoConfig(
        # LLM Settings
        thinking_mode=False,
        temperature=0.0,  # Very deterministic for document extraction
        max_tokens=2000,
        # Force exact prompts for INVOICE model
        force_prompt={
            "system_prompt": INVOICE_SYSTEM_PROMPT,
            "user_prompt_builder": build_invoice_user_prompt,
            "user_prompt_template": INVOICE_USER_PROMPT_TEMPLATE,
        },
        # Post-processing
        validate_json_output=True,
        clean_json_output=False,  # Model should output clean JSON
        fill_missing_with_null=False,  # Let the model decide what to return
        # Error handling
        max_retries=2,
        retry_with_simpler_prompt=False,  # Don't simplify - model expects exact format
        fallback_to_regex_only=False,
    )
    return config
