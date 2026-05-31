"""
Fast Processing Preset Configuration.

Optimized for speed with acceptable accuracy.
Best for: Batch processing, quick previews, development/testing
Trade-off: Lower accuracy, may miss small details
"""

from configs.pipeline_config import PipelineConfig
from configs.layout_config import LayoutConfig
from configs.orientation_config import OrientationConfig
from configs.ocr_config import OCRConfig
from configs.table_config import TableConfig
from configs.markdown_config import MarkdownConfig
from configs.key_info_config import KeyInfoConfig


def get_fast_processing_config():
    """
    Get fast processing preset configuration.

    Returns:
        Dictionary containing all configuration objects
    """

    pipeline_config = PipelineConfig(
        save_intermediates=False,
        save_visualizations=False,
        use_page_orientation_correction=False,  # Skip for speed
        use_layout_relabeler=False,  # Skip for speed
        use_table_rotation=False,  # Skip table rotation for speed
        use_table_classification=True,
        use_key_info_extraction=True,
        table_recognition_method_if_classification_off="auto",
        table_extraction_fallback=False,  # No fallback for speed
        batch_processing=True,
        parallel_processing=True,
        max_workers=8,
        verbose_logging=False,
    )

    layout_config = LayoutConfig(
        conf_threshold=0.3,  # Higher threshold, fewer detections
        iou_threshold=0.45,
        merge_text_blocks=True,
        merge_table_blocks=True,
    )

    orientation_config = OrientationConfig(
        page_orientation_confidence_threshold=0.8,  # Only if very confident
        table_rotation_aggregation="mean",  # Faster
        table_rotation_interpolation="BILINEAR",  # Fastest
    )

    ocr_config = OCRConfig(
        quality_preset="fast",
    )

    table_config = TableConfig(
        table_cls_confidence_threshold=0.7,
        table_retry_on_failure=False,
        table_max_retries=0,
        save_table_crops=False,
        save_table_ocr_json=False,
        save_table_debug_images=False,
    )

    markdown_config = MarkdownConfig(
        normalize_whitespace=True,
        remove_empty_lines=True,
        fix_hyphenation=False,  # Skip for speed
        join_fragmented_sentences=False,  # Skip for speed
    )

    key_info_config = KeyInfoConfig(
        thinking_mode=False,  # Faster
        temperature=0.3,
        max_tokens=1000,
        max_retries=1,
        retry_with_simpler_prompt=False,
        extraction_keys=[],
        regex_patterns={},
        regex_descriptions={},
    )

    return {
        "pipeline": pipeline_config,
        "layout": layout_config,
        "orientation": orientation_config,
        "ocr": ocr_config,
        "table": table_config,
        "markdown": markdown_config,
        "key_info": key_info_config,
    }
