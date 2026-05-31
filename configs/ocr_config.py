"""
Configuration for OCR processing using RapidOCR module.
Comprehensive parameters for detection and recognition.

MODEL SELECTION BEHAVIOR:
------------------------
When model paths are set to None (default), RapidOCR will automatically:
1. Select the appropriate model based on your config parameters:
   - det_model_type (mobile/server)
   - det_ocr_version (ppocrv4/ppocrv5)
   - det_lang_type (en/ch/multi)
   - rec_model_type (mobile/server)
   - rec_ocr_version (ppocrv4/ppocrv5)
   - rec_lang_type (en/ch/arabic/etc.)
   - det_engine_type (onnxruntime/openvino)
   - rec_engine_type (onnxruntime/openvino)

2. Download the model if not present in pipeline/rapidocr/models/

3. Use the correct dictionary for the selected recognition model

CUSTOM MODELS:
--------------
Only specify model paths when you want to use custom/finetuned models.
Example:
    det_model_path="path/to/my_custom_det_model.onnx"
    rec_model_path="path/to/my_custom_rec_model.onnx"
    char_dict_path="path/to/my_custom_dict.txt"
"""

from dataclasses import dataclass
from typing import Literal, Optional, List
import json


@dataclass
class OCRConfig:
    """OCR processing configuration for RapidOCR module."""

    # ==================== MODEL PATHS ====================
    # Leave as None for automatic model selection (RECOMMENDED)
    # RapidOCR will select and download the appropriate model based on the config parameters below
    det_model_path: Optional[str] = None
    rec_model_path: Optional[str] = None
    char_dict_path: Optional[str] = None
    cls_model_path: Optional[str] = None  # For angle classification
    config_yaml_path: str = "pipeline/rapidocr/config.yaml"

    # ==================== DETECTION MODEL CONFIG ====================
    det_model_type: Literal["mobile", "server"] = "server"
    """Detection model size: 'mobile' (faster, smaller) or 'server' (better quality, larger)"""

    det_ocr_version: Literal["ppocrv4", "ppocrv5"] = "ppocrv4"
    """Detection model OCR version: PPOCRv4 or PPOCRv5"""

    det_lang_type: Literal["ch", "en", "multi"] = "en"
    """Language for detection model"""

    det_engine_type: Literal["onnxruntime", "openvino"] = "openvino"
    """Detection inference engine: 'onnxruntime' (GPU/CPU) or 'openvino' (CPU optimized)"""

    # ==================== RECOGNITION MODEL CONFIG ====================
    rec_model_type: Literal["mobile", "server"] = "mobile"
    """Recognition model size: 'mobile' (faster, smaller) or 'server' (better quality, larger)"""

    rec_ocr_version: Literal["ppocrv4", "ppocrv5"] = "ppocrv5"
    """Recognition model OCR version: PPOCRv4 or PPOCRv5"""

    rec_lang_type: Literal[
        "ch",
        "en",
        "arabic",
        "chinese_cht",
        "cyrillic",
        "devanagari",
        "japan",
        "korean",
        "ka",
        "latin",
        "ta",
        "te",
        "eslav",
        "th",
        "el",
    ] = "en"
    """Language for recognition model"""

    rec_engine_type: Literal["onnxruntime", "openvino"] = "openvino"
    """Recognition inference engine: 'onnxruntime' (GPU/CPU) or 'openvino' (CPU optimized)"""

    # ==================== DEVICE ====================
    device: str = "cuda"  # "cuda" or "cpu"

    # ==================== PREPROCESSING - GENERAL ====================
    normalize_scale: float = 1.0 / 255.0
    """Scale factor for normalizing pixel values (0-255 -> 0-1)"""

    # ==================== DETECTION PREPROCESSING ====================
    det_limit_side_len: int = 1280
    """Maximum side length for detection input images.
    Higher = better detection of small text but slower
    Lower = faster but may miss small text
    Recommended: 640 (fast), 960 (balanced), 1280 (quality)
    """

    det_limit_type: Literal["max", "min"] = "max"
    """How to apply the limit:
    'max': limit longest side (good for large images)
    'min': limit shortest side (ensures minimum resolution)
    """

    detection_normalize_mean: Optional[List[float]] = None  # [0.485, 0.456, 0.406]
    detection_normalize_std: Optional[List[float]] = None  # [0.229, 0.224, 0.225]

    # ==================== DETECTION PARAMETERS ====================
    det_thresh: float = 0.3
    """Binary threshold for detection probability map (0.0-1.0).
    Lower = more detections but may include noise
    Higher = fewer but more confident detections
    Recommended: 0.3 (balanced), 0.25 (sensitive), 0.35 (strict)
    """

    det_box_thresh: float = 0.7
    """Minimum confidence score for detected text boxes (0.0-1.0).
    Lower = more boxes but may include false positives
    Higher = only high-confidence boxes
    Recommended: 0.6 (lenient), 0.7 (balanced), 0.75 (strict)
    """

    det_max_candidates: int = 1000
    """Maximum number of text box candidates per image.
    Higher = can detect more text but slower
    Lower = faster but may miss some text
    """

    det_unclip_ratio: float = 1.5
    """Expansion factor for detected text boxes.
    Larger = bigger boxes (more context around text)
    Smaller = tighter boxes (less background)
    Range: 1.0-3.0 typical
    Recommended: 1.5 (conservative), 2.0 (expanded)
    """

    det_min_size: int = 3
    """Minimum side length (pixels) for detected boxes.
    Filters out very small detections (likely noise)
    """

    det_score_mode: Literal["fast", "slow"] = "fast"
    """Box confidence scoring method:
    'fast': bounding box mean (faster)
    'slow': polygon mean (more accurate)
    """

    det_use_dilation: bool = False
    """Apply morphological dilation to binary mask.
    True: helps connect nearby text components
    False: better for well-separated text
    """

    det_dilation_kernel: Optional[List[List[int]]] = None  # [[1,1], [1,1]]
    """Dilation kernel size (only if det_use_dilation=True)"""

    det_batch_size: int = 4
    """Detection batch size for processing multiple image crops.
    Higher = faster but more GPU memory
    Lower = slower but less memory
    Recommended: 2 (conservative), 4 (balanced), 6 (fast)
    Note: Detection is more memory-intensive than recognition
    """

    # ==================== RECOGNITION PREPROCESSING ====================
    rec_image_shape: tuple = (3, 48, 320)
    """Target shape for recognition: (channels, height, width).
    Height affects text clarity
    Width affects max text length
    Common: (3, 32, 320), (3, 48, 320), (3, 64, 640)
    """

    rec_batch_size: int = 6
    """Recognition batch size.
    Higher = faster but more memory
    Lower = slower but less memory
    Recommended: 4 (safe), 6 (balanced), 10 (fast)
    """

    recognition_normalize_mean: Optional[List[float]] = None  # [0.5, 0.5, 0.5]
    recognition_normalize_std: Optional[List[float]] = None  # [0.5, 0.5, 0.5]

    # ==================== RECOGNITION PARAMETERS ====================
    rec_use_space_char: bool = True
    """Whether to recognize spaces between words"""

    rec_confidence_threshold: float = 0.0
    """Minimum confidence for recognition results (0.0-1.0).
    0.0 = no filtering (return all)
    0.5 = moderate filtering
    0.7 = strict filtering
    """

    rec_inference_workers: int = (
        1  # Benchmark: 1 worker is optimal. Batch 16 can be faster but higher variance.
    )
    """Number of parallel workers for recognition inference.
    Higher = better CPU utilization (if engine supports it)
    Recommended: 2-4 for OpenVINO/ONNXRuntime
    """

    # ==================== CROPPING PARAMETERS ====================
    crop_padding: int = 18
    """Padding (pixels) when cropping regions for OCR.
    Prevents edge text from being cut off
    Recommended: 10-25 pixels
    """

    crop_interpolation: Literal["CUBIC", "LINEAR", "NEAREST"] = "CUBIC"
    """Interpolation for perspective transform when cropping"""

    # ==================== PROCESSING OPTIONS ====================
    use_angle_cls: bool = True
    """Use angle classification to handle rotated text"""

    lang: str = "en"
    """Language for OCR: 'en', 'french', 'ch', etc."""

    detection_mode: Literal["crop_first", "full_page_first"] = "crop_first"
    """Detection mode:
    'crop_first': Crop regions first, then run detection on each crop (better for small details, slower)
    'full_page_first': Run detection on full page, then map to regions (faster, may miss small details in complex layouts)
    """

    # ==================== QUALITY PRESETS ====================
    quality_preset: Optional[
        Literal["high_quality", "fast", "balanced", "small_text", "noisy_image"]
    ] = None
    """Use predefined quality preset. Overrides individual parameters.

    Presets:
    - high_quality: Prioritizes accuracy (high resolution, strict thresholds)
    - fast: Prioritizes speed (lower resolution, relaxed thresholds)
    - balanced: Good trade-off (default values)
    - small_text: Optimized for small text detection
    - noisy_image: Better for low-quality/noisy images
    """

    def __post_init__(self):
        """Apply quality preset if specified."""
        if self.quality_preset:
            self.apply_preset()

    def apply_preset(self):
        """Apply the selected quality preset."""
        if self.quality_preset == "high_quality":
            self.det_limit_side_len = 1280
            self.det_thresh = 0.25
            self.det_box_thresh = 0.75
            self.det_unclip_ratio = 1.8
            self.det_score_mode = "slow"
            self.det_batch_size = 3

            self.rec_batch_size = 3

        elif self.quality_preset == "fast":
            self.det_limit_side_len = 640
            self.det_thresh = 0.35
            self.det_box_thresh = 0.65
            self.det_unclip_ratio = 1.3
            self.det_max_candidates = 500
            self.det_batch_size = 6

            self.rec_batch_size = 10

        elif self.quality_preset == "small_text":
            self.det_limit_side_len = 1280
            self.det_limit_type = "min"
            self.det_thresh = 0.25
            self.det_box_thresh = 0.6
            self.det_min_size = 2
            self.det_unclip_ratio = 2.0

        elif self.quality_preset == "noisy_image":
            self.det_thresh = 0.35
            self.det_box_thresh = 0.75
            self.det_use_dilation = True
            self.det_min_size = 5
            self.det_score_mode = "slow"

    def validate(self) -> tuple[bool, list[str]]:
        """
        Validate configuration parameters.

        Returns:
            Tuple of (is_valid, error_messages)
        """
        errors = []

        # Validate device
        if self.device not in ["cuda", "cpu"] and not self.device.startswith("cuda:"):
            errors.append(f"Invalid device: {self.device}")

        # Validate detection parameters
        if not 0.0 <= self.det_thresh <= 1.0:
            errors.append("det_thresh must be between 0.0 and 1.0")

        if not 0.0 <= self.det_box_thresh <= 1.0:
            errors.append("det_box_thresh must be between 0.0 and 1.0")

        if self.det_max_candidates < 1:
            errors.append("det_max_candidates must be >= 1")

        if self.det_unclip_ratio < 1.0:
            errors.append("det_unclip_ratio must be >= 1.0")

        if self.det_min_size < 1:
            errors.append("det_min_size must be >= 1")

        if self.det_limit_side_len < 320:
            errors.append("det_limit_side_len should be >= 320")

        if self.det_batch_size < 1:
            errors.append("det_batch_size must be >= 1")

        # Validate recognition parameters
        if not 0.0 <= self.rec_confidence_threshold <= 1.0:
            errors.append("rec_confidence_threshold must be between 0.0 and 1.0")

        if self.rec_batch_size < 1:
            errors.append("rec_batch_size must be >= 1")

        if len(self.rec_image_shape) != 3:
            errors.append("rec_image_shape must be (channels, height, width)")

        if self.rec_inference_workers < 1:
            errors.append("rec_inference_workers must be >= 1")

        # Validate cropping
        if self.crop_padding < 0:
            errors.append("crop_padding must be >= 0")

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
    def from_dict(cls, config_dict: dict) -> "OCRConfig":
        """Create configuration from dictionary."""
        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered_dict = {k: v for k, v in config_dict.items() if k in valid_fields}
        return cls(**filtered_dict)

    @classmethod
    def from_json(cls, filepath: str) -> "OCRConfig":
        """Load configuration from JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)
