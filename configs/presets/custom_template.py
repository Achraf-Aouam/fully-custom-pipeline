"""
Custom Configuration Template.

Use this as a starting point for creating your own custom configurations.
Copy this file and modify the values according to your needs.
"""

from configs.pipeline_config import PipelineConfig
from configs.layout_config import LayoutConfig
from configs.orientation_config import OrientationConfig
from configs.ocr_config import OCRConfig
from configs.table_config import TableConfig
from configs.markdown_config import MarkdownConfig
from configs.key_info_config import KeyInfoConfig


def get_custom_config():
    """
    Get custom configuration template.

    Modify this function to create your own custom configuration.

    Returns:
        Dictionary containing all configuration objects
    """

    # ==================== PIPELINE CONFIGURATION ====================
    pipeline_config = PipelineConfig(
        # Input/Output
        input_path="input/",
        output_dir="output/",
        save_intermediates=True,
        save_visualizations=True,
        # Module Control
        use_page_orientation_correction=True,
        use_layout_relabeler=True,
        use_table_rotation=True,  # Enable/disable table rotation (applied to full page with expand)
        use_table_classification=True,
        use_key_info_extraction=True,
        # Table Recognition Strategy
        table_recognition_method_if_classification_off="auto",  # "auto", "wired", "wireless", "llm_based"
        wired_table_recognition_method="wired",  # "wired", "llm_based"
        wireless_table_recognition_method="wireless",  # "wireless", "llm_based"
        table_extraction_fallback=True,
        table_fallback_method="llm_based",
        # Processing
        batch_processing=False,
        parallel_processing=False,
        max_workers=4,
        # Debugging
        debug_mode=False,
        verbose_logging=True,
    )

    # ==================== LAYOUT DETECTION ====================
    layout_config = LayoutConfig(
        model_path="models/Layout/YOLO/doclayout_yolo_docstructbench_imgsz1280_2501.pt",
        device="cuda",
        conf_threshold=0.2,
        iou_threshold=0.45,
        img_size=1280,
        merge_text_blocks=True,
        merge_table_blocks=True,
    )

    # ==================== ORIENTATION CORRECTION ====================
    orientation_config = OrientationConfig(
        page_orientation_model_path="WIP/orientation/PP-LCNet_x1_0_doc_ori.onnx",
        page_orientation_confidence_threshold=0.7,
        table_rotation_aggregation="mean",  # "mean", "median", "weighted_mean"
        table_rotation_interpolation="BICUBIC",  # "LANCZOS", "BICUBIC", "BILINEAR"
        table_rotation_expand=True,  # Expand canvas to fit rotated content (True recommended)
    )

    # ==================== OCR PROCESSING ====================
    ocr_config = OCRConfig(
        det_model_path="WIP/paddle_torch/models/Multilingual_PP-OCRv3_det_infer.pth",
        rec_model_path="WIP/paddle_torch/models/en_PP-OCRv5_rec_infer.pth",
        char_dict_path="WIP/paddle_torch/dicts/ppocrv5_en_dict.txt",
        device="cuda",
        # Quality Preset (overrides individual parameters)
        quality_preset=None,  # None, "high_quality", "fast", "balanced", "small_text", "noisy_image"
        # Or set individual parameters:
        det_limit_side_len=960,
        det_thresh=0.3,
        det_box_thresh=0.7,
        det_unclip_ratio=1.5,
        rec_batch_size=6,
    )

    # ==================== TABLE RECOGNITION ====================
    table_config = TableConfig(
        # Classification
        table_cls_model_path="WIP/table_classification/PP-LCNet_x1_0_table_cls.onnx",
        table_cls_confidence_threshold=0.7,
        # Wired Table Recognition
        wired_h_threshold=100,
        wired_h_min_length=200,
        wired_v_threshold=100,
        wired_v_min_length=15,
        wired_use_external_ocr=True,
        # Wireless Table Recognition (LORE)
        lore_detect_model_path="WIP/wireless_table/package/models/lore_detect.onnx",
        lore_process_model_path="WIP/wireless_table/package/models/lore_process.onnx",
        lore_need_ocr=True,
        lore_ocr_match_threshold=0.5,
        # LLM-based Extraction
        table_llm_model="hf.co/unsloth/Qwen3-0.6B-GGUF:Q8_0",
        llm_thinking_mode=False,
        llm_temperature=0.2,
        llm_max_tokens=2000,
        # Error Handling
        table_extraction_timeout=30.0,
        table_retry_on_failure=True,
        table_max_retries=2,
        # Debug
        save_table_crops=True,
        save_table_ocr_json=True,
        save_table_debug_images=False,
    )

    # ==================== MARKDOWN GENERATION ====================
    markdown_config = MarkdownConfig(
        # Formatting
        title_format="# {text}",
        heading_format="## {text}",
        paragraph_format="{text}",
        caption_format="*{text}*",
        # Table Format
        table_format="html",  # "html", "markdown", "both"
        # Spacing
        element_spacing=1,
        paragraph_spacing=1,
        section_spacing=2,
        # Text Processing
        normalize_whitespace=True,
        remove_empty_lines=True,
        fix_hyphenation=False,
        join_fragmented_sentences=False,
    )

    # ==================== KEY INFORMATION EXTRACTION ====================
    key_info_config = KeyInfoConfig(
        # LLM Settings
        key_info_llm_model="hf.co/unsloth/Qwen3-0.6B-GGUF:Q8_0",
        llm_provider="ollama",
        thinking_mode=True,  # True or False
        temperature=0.2,
        max_tokens=1500,
        # Extraction Targets
        extraction_keys=[],  # Define specific keys or leave empty for LLM to decide
        validation_rules={},  # Define validation rules for each key
        # Regex Candidates
        regex_patterns={},  # Define your regex patterns here per field
        regex_descriptions={},  # Describe what each pattern matches
        regex_max_candidates_per_key=10,
        # Post-processing
        validate_json_output=True,
        clean_json_output=True,
        # Error Handling
        max_retries=2,
        fallback_to_regex_only=True,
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
