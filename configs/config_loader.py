"""
Configuration loader utility.

Provides functions to load, merge, and manage configurations from various sources:
- Preset configurations
- JSON/YAML files
- Dictionary overrides
- Command-line arguments
"""

import json
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, Union
import logging

from configs.pipeline_config import PipelineConfig
from configs.layout_config import LayoutConfig
from configs.orientation_config import OrientationConfig
from configs.ocr_config import OCRConfig
from configs.table_config import TableConfig
from configs.markdown_config import MarkdownConfig
from configs.key_info_config import KeyInfoConfig

# Import presets
from configs.presets import (
    get_high_quality_config,
    get_fast_processing_config,
    get_balanced_config,
    get_custom_config,
    get_vehicle_document_config,
    get_order_document_config,
    get_order_document2_config,
    get_order_document2_codex_config,
    get_new_vehicle_document_config,
    get_order_document3_config,
    get_order_document3_codex_config,
    get_invoice_document_config,
)

logger = logging.getLogger(__name__)


class ConfigLoader:
    """Configuration loader and manager."""

    PRESET_MAP = {
        "high_quality": get_high_quality_config,
        "fast": get_fast_processing_config,
        "balanced": get_balanced_config,
        "custom": get_custom_config,
        "vehicle_document": get_vehicle_document_config,
        "order_document": get_order_document_config,
        "order_document2": get_order_document2_config,
        "order_document2_codex": get_order_document2_codex_config,
        "new_vehicle_document": get_new_vehicle_document_config,
        "order_document3": get_order_document3_config,
        "order_document3_codex": get_order_document3_codex_config,
        "invoice_document": get_invoice_document_config,
    }

    CONFIG_CLASSES = {
        "pipeline": PipelineConfig,
        "layout": LayoutConfig,
        "orientation": OrientationConfig,
        "ocr": OCRConfig,
        "table": TableConfig,
        "markdown": MarkdownConfig,
        "key_info": KeyInfoConfig,
    }

    @classmethod
    def load_preset(cls, preset_name: str) -> Dict[str, Any]:
        """
        Load a preset configuration.

        Args:
            preset_name: Name of preset ("high_quality", "fast", "balanced", "custom")

        Returns:
            Dictionary of configuration objects

        Raises:
            ValueError: If preset name is invalid
        """
        if preset_name not in cls.PRESET_MAP:
            available = ", ".join(cls.PRESET_MAP.keys())
            raise ValueError(f"Unknown preset: {preset_name}. Available: {available}")

        logger.info(f"Loading preset configuration: {preset_name}")
        return cls.PRESET_MAP[preset_name]()

    @classmethod
    def load_from_file(cls, filepath: Union[str, Path]) -> Dict[str, Any]:
        """
        Load configuration from JSON or YAML file.

        Args:
            filepath: Path to configuration file (.json or .yaml/.yml)

        Returns:
            Dictionary of configuration objects

        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If file format is unsupported
        """
        filepath = Path(filepath)

        if not filepath.exists():
            raise FileNotFoundError(f"Configuration file not found: {filepath}")

        logger.info(f"Loading configuration from file: {filepath}")

        # Read file
        with open(filepath, "r", encoding="utf-8") as f:
            if filepath.suffix == ".json":
                config_dict = json.load(f)
            elif filepath.suffix in [".yaml", ".yml"]:
                config_dict = yaml.safe_load(f)
            else:
                raise ValueError(f"Unsupported file format: {filepath.suffix}")

        # Convert to config objects
        return cls._dict_to_config_objects(config_dict)

    @classmethod
    def load_from_dict(cls, config_dict: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """
        Load configuration from dictionary.

        Args:
            config_dict: Nested dictionary with config sections
                Example: {"pipeline": {...}, "layout": {...}}

        Returns:
            Dictionary of configuration objects
        """
        logger.info("Loading configuration from dictionary")
        return cls._dict_to_config_objects(config_dict)

    @classmethod
    def merge_configs(
        cls,
        base_config: Dict[str, Any],
        override_config: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Merge configurations with priority: kwargs > override_config > base_config.

        Args:
            base_config: Base configuration (from preset or file)
            override_config: Optional override configuration
            **kwargs: Individual parameter overrides

        Returns:
            Merged configuration dictionary
        """
        logger.info("Merging configurations")

        # Start with base config
        merged = base_config.copy()

        # Apply override config if provided
        if override_config:
            for section_name, section_config in override_config.items():
                if section_name in merged:
                    # Merge section-level overrides
                    merged[section_name] = cls._merge_config_object(
                        merged[section_name], section_config
                    )
                else:
                    merged[section_name] = section_config

        # Apply individual parameter overrides from kwargs
        for key, value in kwargs.items():
            # Parse key format: "section.parameter" or "section_parameter"
            if "." in key:
                section_name, param_name = key.split(".", 1)
            elif "_" in key:
                parts = key.split("_", 1)
                section_name, param_name = parts[0], parts[1] if len(parts) > 1 else key
            else:
                continue  # Skip unrecognized format

            if section_name in merged:
                # Update parameter in config object
                if hasattr(merged[section_name], param_name):
                    setattr(merged[section_name], param_name, value)
                    logger.debug(f"Override: {section_name}.{param_name} = {value}")

        return merged

    @classmethod
    def save_config(cls, config: Dict[str, Any], filepath: Union[str, Path]):
        """
        Save configuration to file.

        Args:
            config: Configuration dictionary with config objects
            filepath: Output filepath (.json or .yaml/.yml)
        """
        filepath = Path(filepath)
        logger.info(f"Saving configuration to: {filepath}")

        # Convert config objects to dictionaries
        config_dict = {}
        for section_name, config_obj in config.items():
            if hasattr(config_obj, "to_dict"):
                config_dict[section_name] = config_obj.to_dict()
            else:
                config_dict[section_name] = config_obj

        # Write to file
        with open(filepath, "w", encoding="utf-8") as f:
            if filepath.suffix == ".json":
                json.dump(config_dict, f, indent=2)
            elif filepath.suffix in [".yaml", ".yml"]:
                yaml.dump(config_dict, f, default_flow_style=False)
            else:
                raise ValueError(f"Unsupported file format: {filepath.suffix}")

    @classmethod
    def validate_config(cls, config: Dict[str, Any]) -> bool:
        """
        Validate all configuration objects.

        Args:
            config: Configuration dictionary with config objects

        Returns:
            True if all configs are valid

        Raises:
            ValueError: If any configuration is invalid
        """
        logger.info("Validating configuration")
        all_errors = []

        for section_name, config_obj in config.items():
            if hasattr(config_obj, "validate"):
                is_valid, errors = config_obj.validate()
                if not is_valid:
                    all_errors.extend([f"{section_name}: {err}" for err in errors])

        if all_errors:
            error_msg = "Configuration validation failed:\n" + "\n".join(all_errors)
            logger.error(error_msg)
            raise ValueError(error_msg)

        logger.info("Configuration validation successful")
        return True

    @classmethod
    def _dict_to_config_objects(
        cls, config_dict: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Convert nested dictionary to configuration objects.

        Args:
            config_dict: Nested dictionary with config sections

        Returns:
            Dictionary of configuration objects
        """
        config_objects = {}

        for section_name, section_dict in config_dict.items():
            if section_name in cls.CONFIG_CLASSES:
                config_class = cls.CONFIG_CLASSES[section_name]
                config_objects[section_name] = config_class.from_dict(section_dict)
            else:
                logger.warning(f"Unknown config section: {section_name}")
                config_objects[section_name] = section_dict

        return config_objects

    @classmethod
    def _merge_config_object(cls, base_obj: Any, override_dict: Dict[str, Any]) -> Any:
        """
        Merge configuration object with override dictionary.

        Args:
            base_obj: Base configuration object
            override_dict: Dictionary with override values

        Returns:
            Updated configuration object
        """
        for key, value in override_dict.items():
            if hasattr(base_obj, key):
                setattr(base_obj, key, value)

        return base_obj


# Convenience functions


def load_config(
    preset: Optional[str] = None,
    config_file: Optional[Union[str, Path]] = None,
    **overrides,
) -> Dict[str, Any]:
    """
    Load configuration with optional overrides.

    Priority: overrides > config_file > preset > defaults

    Args:
        preset: Preset name ("high_quality", "fast", "balanced")
        config_file: Path to config file (JSON or YAML)
        **overrides: Individual parameter overrides

    Returns:
        Dictionary of configuration objects

    Example:
        >>> config = load_config(
        ...     preset="balanced",
        ...     pipeline_verbose_logging=False,
        ...     ocr_det_thresh=0.4
        ... )
    """
    # Start with defaults (balanced preset)
    if preset:
        config = ConfigLoader.load_preset(preset)
    elif config_file:
        config = ConfigLoader.load_from_file(config_file)
    else:
        # Default to balanced preset
        config = ConfigLoader.load_preset("balanced")

    # Apply overrides
    if overrides:
        config = ConfigLoader.merge_configs(config, **overrides)

    # Validate
    ConfigLoader.validate_config(config)

    return config


def save_config(config: Dict[str, Any], filepath: Union[str, Path]):
    """
    Save configuration to file.

    Args:
        config: Configuration dictionary with config objects
        filepath: Output filepath (.json or .yaml/.yml)
    """
    ConfigLoader.save_config(config, filepath)


def get_default_config() -> Dict[str, Any]:
    """
    Get default (balanced) configuration.

    Returns:
        Dictionary of configuration objects
    """
    return load_config(preset="balanced")
