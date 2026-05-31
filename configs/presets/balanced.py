"""
Balanced Preset Configuration.

Balanced trade-off between speed and accuracy.
Best for: General purpose document processing
Trade-off: Reasonable balance of speed and accuracy
"""

from configs.pipeline_config import PipelineConfig
from configs.layout_config import LayoutConfig
from configs.orientation_config import OrientationConfig
from configs.ocr_config import OCRConfig
from configs.table_config import TableConfig
from configs.markdown_config import MarkdownConfig
from configs.key_info_config import KeyInfoConfig


def get_balanced_config():
    """
    Get balanced preset configuration.

    Returns:
        Dictionary containing all configuration objects
    """

    pipeline_config = PipelineConfig(
        save_intermediates=True,
        save_visualizations=True,  # Enable visualizations for debugging
        use_page_orientation_correction=True,
        use_layout_relabeler=True,
        use_table_rotation=True,  # Enable table rotation (applied to full page with expand)
        use_table_classification=True,
        use_key_info_extraction=True,
        table_extraction_fallback=True,
        table_fallback_method="llm_based",
        batch_processing=False,
        parallel_processing=False,
        verbose_logging=True,
    )

    layout_config = LayoutConfig(
        conf_threshold=0.2,
        iou_threshold=0.45,
        merge_text_blocks=True,
        merge_table_blocks=True,
    )

    orientation_config = OrientationConfig(
        page_orientation_confidence_threshold=0.7,
        table_rotation_aggregation="mean",
        table_rotation_interpolation="BICUBIC",
        table_rotation_expand=True,  # Expand canvas to fit rotated content
    )

    ocr_config = OCRConfig(
        quality_preset="balanced",
        # Improve detection sensitivity for better text extraction
        det_thresh=0.2,  # Lower threshold to catch more text (was 0.3)
        det_box_thresh=0.5,  # Lower confidence threshold (was 0.7)
        rec_confidence_threshold=0.3,  # Accept lower confidence OCR results (was 0.5)
        det_limit_side_len=1280,  # Higher resolution for better quality (was 960)
    )

    table_config = TableConfig(
        table_cls_confidence_threshold=0.7,
        table_retry_on_failure=True,
        table_max_retries=2,
        save_table_crops=True,
        save_table_ocr_json=True,
        save_table_debug_images=False,
    )

    markdown_config = MarkdownConfig(
        normalize_whitespace=True,
        remove_empty_lines=True,
        fix_hyphenation=False,
        join_fragmented_sentences=False,
    )

    key_info_config = KeyInfoConfig(
        thinking_mode=True,
        temperature=0.2,
        max_tokens=1500,
        max_retries=2,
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
