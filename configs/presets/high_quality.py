"""
High Quality Preset Configuration.

Optimized for maximum accuracy and detail detection.
Best for: Final production documents, archival processing
Trade-off: Slower processing, higher resource usage
"""

from configs.pipeline_config import PipelineConfig
from configs.layout_config import LayoutConfig
from configs.orientation_config import OrientationConfig
from configs.ocr_config import OCRConfig
from configs.table_config import TableConfig
from configs.markdown_config import MarkdownConfig
from configs.key_info_config import KeyInfoConfig


def get_high_quality_config():
    """
    Get high quality preset configuration.

    Returns:
        Dictionary containing all configuration objects
    """

    pipeline_config = PipelineConfig(
        save_intermediates=True,
        save_visualizations=True,
        use_page_orientation_correction=True,
        use_layout_relabeler=True,
        use_table_rotation=True,  # Enable table rotation (applied to full page with expand)
        use_table_classification=True,
        use_key_info_extraction=True,
        wired_table_recognition_method="wired",
        wireless_table_recognition_method="wireless",
        table_extraction_fallback=True,
        table_fallback_method="llm_based",
        batch_processing=False,
        parallel_processing=False,
        verbose_logging=True,
    )

    layout_config = LayoutConfig(
        conf_threshold=0.15,  # Lower threshold for more detections
        iou_threshold=0.45,
        img_size=1280,  # High resolution for better small element detection
        merge_text_blocks=True,
        merge_table_blocks=True,
    )

    orientation_config = OrientationConfig(
        page_orientation_confidence_threshold=0.6,  # More lenient
        table_rotation_aggregation="median",  # More robust
        table_rotation_interpolation="LANCZOS",  # Highest quality
        table_rotation_expand=True,  # Expand canvas to fit rotated content
    )

    ocr_config = OCRConfig(
        quality_preset="high_quality",  # Sets det_batch_size=2, rec_batch_size=4

        # det_thresh=0.2,
        # det_box_thresh=0.5,
        # det_unclip_ratio=2.2,
    )

    table_config = TableConfig(
        table_cls_confidence_threshold=0.6,
        table_retry_on_failure=True,
        table_max_retries=3,
        save_table_crops=True,
        save_table_ocr_json=True,
        wired_merge_h_max_diff=10,
        wired_merge_v_max_diff=5,
    )

    markdown_config = MarkdownConfig(
        normalize_whitespace=True,
        remove_empty_lines=True,
        fix_hyphenation=True,
        join_fragmented_sentences=True,
    )

    key_info_config = KeyInfoConfig(
        thinking_mode=True,
        temperature=0.1,  # Very deterministic
        max_tokens=2000,
        max_retries=3,
        # Empty extraction_keys = LLM will extract all important keys
        extraction_keys=[],
        # No regex patterns by default - user can customize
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
