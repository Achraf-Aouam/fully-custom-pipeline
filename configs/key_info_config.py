"""
Configuration for key information extraction module.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable
import json


@dataclass
class KeyInfoConfig:
    """Key information extraction configuration."""

    # ==================== LLM SETTINGS ====================
    key_info_llm_model: str = "qwen3:0.6b"
    # key_info_llm_model: str = "qwen3:0.6b"
    """LLM model for extraction. Examples:
    - "qwen3:0.6b" (Ollama)
    - "granite4:350m-h"
    - "hf.co/unsloth/Qwen3-0.6B-GGUF:Q8_0" (HuggingFace)
    - "gpt-4" (OpenAI API)
    """

    llm_provider: str = "llamacpp"
    """LLM provider/API to use. Options: ollama, openai, huggingface, llamacpp"""

    llm_api_key: Optional[str] = None
    """API key if using external provider."""

    llm_base_url: Optional[str] = "http://localhost:8080/v1/chat/completions"
    """Base URL for API (if not using default)."""

    # ==================== GENERATION PARAMETERS ====================
    thinking_mode: bool = False
    """Enable thinking/reasoning mode in LLM (if supported)."""

    temperature: float = 0.0
    """LLM temperature (0.0-1.0). Lower = more deterministic."""

    max_tokens: int = 1500
    """Maximum tokens for LLM response."""

    top_p: float = 0.9
    """Nucleus sampling parameter."""

    timeout: float = 120.0
    """Timeout for LLM request in seconds."""

    # ==================== EXTRACTION TARGETS ====================
    extraction_keys: List[str] = field(default_factory=list)
    """List of keys to extract from document.
    Examples:
    - ["numero_de_chassis", "marque", "modele", "date_premiere_immatriculation"]
    - ["invoice_number", "invoice_date", "total_amount", "vendor_name"]
    - ["passport_number", "full_name", "date_of_birth", "expiry_date"]
    
    If empty list: LLM will extract all important identifying keys and metadata
    """

    validation_rules: Dict[str, str] = field(default_factory=dict)
    """Validation rules/descriptions for each extraction key.
    Example:
    {
        "numero_de_chassis": "17-character alphanumeric VIN code",
        "date_premiere_immatriculation": "Date in DD/MM/YYYY format",
        "marque": "Vehicle manufacturer/brand name"
    }
    """

    # ==================== REGEX CANDIDATE EXTRACTION ====================
    regex_patterns: Dict[str, str] = field(default_factory=dict)
    """Regex patterns to find candidate values in document.
    Each pattern finds candidates for a specific field.
    Example:
    {
        "numero_de_chassis": r"\\b[A-Z0-9]{17}\\b",
        "email": r"\\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Z|a-z]{2,}\\b",
        "phone": r"\\b\\d{2,3}[-.]?\\d{3}[-.]?\\d{4}\\b"
    }
    
    If empty dict: No regex candidate extraction
    """

    regex_descriptions: Dict[str, str] = field(default_factory=dict)
    """Human-readable descriptions for each regex pattern.
    Used in LLM prompt to explain what candidates represent.
    Example:
    {
        "numero_de_chassis": "Vehicle Identification Numbers (VIN)",
        "email": "Email addresses found in document",
        "phone": "Phone numbers in various formats"
    }
    """

    regex_max_candidates_per_key: int = 10
    """Maximum number of regex candidates per key to include in prompt."""
    regex_max_candidates_per_key: int = 10
    """Maximum number of regex candidates per key to include in prompt."""

    # ==================== PROMPTS ====================
    system_prompt: str = """You are a data extraction assistant specialized in analyzing documents and extracting structured information.

You must:
- Extract only explicitly stated information from the document
- Look beyond the small OCR typos if needed like missing whitespaces, merged text or wrong character
- you can make minute assumptions 
- Return null for missing or uncertain fields
- Validate extracted data according to provided rules (if any)
- Output valid JSON in minified format (no extra whitespace)
- Be accurate and precise in your extractions"""

    # ==================== FORCE PROMPT (for finetuned models) ====================
    force_prompt: Optional[Dict] = None
    """Force exact prompts instead of dynamic generation.
    Use this when you have a finetuned model that expects specific prompts.
    
    Format:
    {
        "system_prompt": "Your exact system prompt string",
        "user_prompt_builder": callable(document_content: str) -> str,
        "user_prompt_template": "Prompt template string with {document_content}",
        "user_prompt": "Prompt prefix string (document content appended)"
    }
    
    When set, the extractor will bypass the dynamic prompt generation
    and use these exact prompts instead.
    
    Example:
        force_prompt = {
            "system_prompt": "You are a document classifier...",
            "user_prompt_builder": lambda content: f"Analyze: {content}"
        }
    """

    # ==================== POST-PROCESSING ====================
    validate_json_output: bool = True
    """Validate that LLM output is valid JSON."""

    clean_json_output: bool = True
    """Attempt to clean/fix malformed JSON."""

    fill_missing_with_null: bool = True
    """Fill missing fields with null instead of omitting."""

    # ==================== RETRY & FALLBACK ====================
    max_retries: int = 2
    """Maximum retry attempts on failure."""

    retry_with_simpler_prompt: bool = True
    """Simplify prompt on retry."""

    fallback_to_regex_only: bool = True
    """Fall back to regex-only extraction if LLM fails."""

    # ==================== OUTPUT FORMAT ====================
    output_pretty_print: bool = True
    """Pretty print JSON output."""

    def validate(self) -> tuple[bool, list[str]]:
        """
        Validate configuration parameters.

        Returns:
            Tuple of (is_valid, error_messages)
        """
        errors = []

        # Validate temperature
        if not 0.0 <= self.temperature <= 2.0:
            errors.append("temperature must be between 0.0 and 2.0")

        # Validate max_tokens
        if self.max_tokens < 1:
            errors.append("max_tokens must be >= 1")

        # Validate top_p
        if not 0.0 <= self.top_p <= 1.0:
            errors.append("top_p must be between 0.0 and 1.0")

        # Validate timeout
        if self.timeout <= 0:
            errors.append("timeout must be > 0")

        # Validate regex max candidates
        if self.regex_max_candidates_per_key < 1:
            errors.append("regex_max_candidates_per_key must be >= 1")

        # Validate max retries
        if self.max_retries < 0:
            errors.append("max_retries must be >= 0")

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
    def from_dict(cls, config_dict: dict) -> "KeyInfoConfig":
        """Create configuration from dictionary."""
        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered_dict = {k: v for k, v in config_dict.items() if k in valid_fields}
        return cls(**filtered_dict)

    @classmethod
    def from_json(cls, filepath: str) -> "KeyInfoConfig":
        """Load configuration from JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)
