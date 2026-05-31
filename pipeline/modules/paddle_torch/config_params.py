"""
Centralized OCR Configuration Parameters
==========================================

This file contains all tweakable parameters for the OCR pipeline.
Parameters are organized by pipeline stage: preprocessing, detection, recognition, and postprocessing.

USAGE:
------
This configuration is OPTIONAL. If this file is not imported or parameters are not set,
the system will use default values from each module.

To use custom parameters, import this file in your code:
    from config_params import OCRConfig
    config = OCRConfig()

Then pass the relevant parameters to your OCR classes.

IMPORTANT:
----------
- Higher threshold values = more selective (fewer detections/recognitions)
- Lower threshold values = more sensitive (more detections/recognitions)
- Adjust based on your specific use case and image quality
"""


class OCRConfig:
    """Centralized configuration for all OCR parameters."""

    # ==========================================================================
    # PREPROCESSING PARAMETERS
    # ==========================================================================

    # --- Image Normalization ---
    # Scale factor for normalizing pixel values (0-255 -> 0-1)
    # Default: 1.0/255.0 (converts to 0-1 range)
    NORMALIZE_SCALE = 1.0 / 255.0

    # Mean values for normalization (per channel: R, G, B)
    # Detection uses ImageNet means, Recognition uses 0.5 for all channels
    DETECTION_NORMALIZE_MEAN = [0.485, 0.456, 0.406]  # ImageNet means
    RECOGNITION_NORMALIZE_MEAN = [0.5, 0.5, 0.5]  # Centered normalization

    # Standard deviation for normalization (per channel: R, G, B)
    DETECTION_NORMALIZE_STD = [0.229, 0.224, 0.225]  # ImageNet stds
    RECOGNITION_NORMALIZE_STD = [0.5, 0.5, 0.5]  # Centered normalization

    # --- Detection Image Resizing ---
    # Maximum side length for detection input images
    # Higher = better detection of small text but slower processing
    # Lower = faster but may miss small text
    # Default: 960
    DET_LIMIT_SIDE_LEN = 960

    # How to apply the limit: 'max' (limit longest side) or 'min' (limit shortest side)
    # 'max': Good for large images, prevents excessive upscaling
    # 'min': Ensures minimum resolution, better for small images
    # Default: 'max'
    DET_LIMIT_TYPE = "max"

    # --- Recognition Image Resizing ---
    # Target shape for recognition input: (channels, height, width)
    # Height affects text clarity, width affects max text length
    # Default: (3, 48, 320) - standard for most use cases
    REC_IMAGE_SHAPE = (3, 48, 320)

    # Recognition batch size - number of text regions processed simultaneously
    # Higher = faster processing but more memory
    # Lower = slower but uses less memory
    # Default: 6
    REC_BATCH_SIZE = 6
    DET_BATCH_STRATEGY = "dynamic"

    # ==========================================================================
    # DETECTION PARAMETERS (DBPostProcess)
    # ==========================================================================

    # --- Binary Threshold ---
    # Threshold for binarizing the detection probability map
    # Pixels with probability > thresh are considered as text
    # Range: 0.0 - 1.0
    # Higher = fewer but more confident detections
    # Lower = more detections but may include noise
    # Default: 0.3
    DET_THRESH = 0.3

    # --- Box Score Threshold ---
    # Minimum confidence score for a detected text box to be kept
    # Range: 0.0 - 1.0
    # Higher = only high-confidence boxes (fewer false positives)
    # Lower = more boxes but may include false positives
    # Default: 0.7 (recommended), 0.6 (more lenient)
    DET_BOX_THRESH = 0.7

    # --- Maximum Candidates ---
    # Maximum number of text box candidates to consider per image
    # Higher = can detect more text regions but slower
    # Lower = faster but may miss some text
    # Default: 1000
    DET_MAX_CANDIDATES = 1000

    # --- Unclip Ratio ---
    # Expansion factor for detected text boxes
    # Larger = bigger boxes (more context around text)
    # Smaller = tighter boxes (less background)
    # Range: 1.0 - 3.0 (typical)
    # Default: 1.5 (conservative), 2.0 (more expansion)
    DET_UNCLIP_RATIO = 1.5

    # --- Minimum Box Size ---
    # Minimum side length (in pixels) for a detected box to be kept
    # Filters out very small detections that are likely noise
    # Higher = filters more aggressively
    # Lower = keeps smaller text regions
    # Default: 3
    DET_MIN_SIZE = 3

    # --- Score Calculation Mode ---
    # Method for calculating box confidence scores
    # 'fast': Uses bounding box mean score (faster)
    # 'slow': Uses polygon mean score (more accurate)
    # Default: 'fast'
    DET_SCORE_MODE = "fast"

    # --- Dilation ---
    # Whether to apply morphological dilation to the binary mask
    # True: Helps connect nearby text components (better for broken characters)
    # False: No dilation (better for well-separated text)
    # Default: False
    DET_USE_DILATION = False

    # Dilation kernel size (only used if DET_USE_DILATION=True)
    # Larger kernel = more aggressive dilation
    # Default: [[1, 1], [1, 1]] (2x2 kernel)
    DET_DILATION_KERNEL = [[1, 1], [1, 1]]

    # ==========================================================================
    # RECOGNITION PARAMETERS
    # ==========================================================================

    # --- Character Dictionary ---
    # Path to the character dictionary file
    # This defines what characters the model can recognize
    # Default: Uses the dictionary specified during initialization
    # (Not included here as it's model-specific and passed during init)

    # --- Space Character ---
    # Whether to use space character in recognition
    # True: Recognizes spaces between words
    # False: Ignores spaces
    # Default: True
    REC_USE_SPACE_CHAR = True

    # ==========================================================================
    # POSTPROCESSING PARAMETERS
    # ==========================================================================

    # --- CTC Decoding ---
    # These parameters are mostly internal to the CTC algorithm
    # and don't typically need adjustment

    # --- Output Filtering ---
    # Minimum confidence threshold for final recognition results
    # Results with confidence < threshold can be filtered
    # Range: 0.0 - 1.0
    # Default: 0.0 (no filtering - return all results)
    # Recommended: 0.5 (moderate filtering), 0.7 (strict filtering)
    REC_CONFIDENCE_THRESHOLD = 0.0

    # ==========================================================================
    # PIPELINE PARAMETERS
    # ==========================================================================

    # --- Device Selection ---
    # Computing device for inference
    # 'cuda': Use GPU (faster, requires CUDA-capable GPU)
    # 'cpu': Use CPU (slower but always available)
    # Default: 'cuda' (falls back to 'cpu' if GPU unavailable)
    DEVICE = "cuda"

    # --- Cropping Parameters ---
    # Interpolation method for perspective transform when cropping text regions
    # cv2.INTER_CUBIC: High quality (slower)
    # cv2.INTER_LINEAR: Good quality (faster)
    # Default: cv2.INTER_CUBIC
    # (This is hardcoded in ocr.py but can be made configurable)

    # ==========================================================================
    # ADVANCED/EXPERIMENTAL PARAMETERS
    # ==========================================================================

    # --- Multi-Scale Detection ---
    # For future implementation: detect at multiple scales
    # SCALES = [0.5, 1.0, 1.5, 2.0]

    # --- NMS (Non-Maximum Suppression) ---
    # For future implementation: remove overlapping boxes
    # NMS_THRESHOLD = 0.3  # IoU threshold for considering boxes as overlapping

    # --- Text Direction ---
    # For future implementation: handle vertical/rotated text
    # DETECT_ORIENTATION = True
    # ALLOWED_ANGLES = [0, 90, 180, 270]

    # ==========================================================================
    # HELPER METHODS
    # ==========================================================================

    @classmethod
    def get_detection_params(cls):
        """
        Get all detection-related parameters as a dictionary.

        Returns:
            dict: Dictionary of detection parameters
        """
        return {
            "thresh": cls.DET_THRESH,
            "box_thresh": cls.DET_BOX_THRESH,
            "max_candidates": cls.DET_MAX_CANDIDATES,
            "unclip_ratio": cls.DET_UNCLIP_RATIO,
            "use_dilation": cls.DET_USE_DILATION,
            "score_mode": cls.DET_SCORE_MODE,
        }

    @classmethod
    def get_detection_preprocessing_params(cls):
        """
        Get detection preprocessing parameters.

        Returns:
            dict: Dictionary of preprocessing parameters for detection
        """
        return {
            "limit_side_len": cls.DET_LIMIT_SIDE_LEN,
            "limit_type": cls.DET_LIMIT_TYPE,
            "scale": cls.NORMALIZE_SCALE,
            "mean": cls.DETECTION_NORMALIZE_MEAN,
            "std": cls.DETECTION_NORMALIZE_STD,
        }

    @classmethod
    def get_recognition_preprocessing_params(cls):
        """
        Get recognition preprocessing parameters.

        Returns:
            dict: Dictionary of preprocessing parameters for recognition
        """
        return {
            "scale": cls.NORMALIZE_SCALE,
            "mean": cls.RECOGNITION_NORMALIZE_MEAN,
            "std": cls.RECOGNITION_NORMALIZE_STD,
            "rec_image_shape": cls.REC_IMAGE_SHAPE,
            "batch_size": cls.REC_BATCH_SIZE,
        }

    @classmethod
    def get_recognition_params(cls):
        """
        Get all recognition-related parameters.

        Returns:
            dict: Dictionary of recognition parameters
        """
        return {
            "use_space_char": cls.REC_USE_SPACE_CHAR,
            "rec_image_shape": cls.REC_IMAGE_SHAPE,
            "batch_size": cls.REC_BATCH_SIZE,
        }

    @classmethod
    def apply(cls):
        """
        Apply this configuration as the global OCRConfig.
        This copies all settings from this config class to OCRConfig.

        Usage:
            HighQualityConfig.apply()
            # Now OCRConfig will use HighQualityConfig values
        """
        # Get the base OCRConfig class
        base_config = OCRConfig if cls != OCRConfig else None

        if base_config is None:
            # Already using OCRConfig, nothing to do
            return

        # Copy all uppercase attributes (configuration parameters)
        for attr in dir(cls):
            if attr.isupper() and not attr.startswith("_"):
                setattr(base_config, attr, getattr(cls, attr))

    @classmethod
    def print_config(cls):
        """Print all configuration parameters with their current values."""
        print("=" * 80)
        print("OCR CONFIGURATION PARAMETERS")
        print("=" * 80)

        print("\n[PREPROCESSING]")
        print(f"  Normalize Scale: {cls.NORMALIZE_SCALE}")
        print(f"  Detection Mean: {cls.DETECTION_NORMALIZE_MEAN}")
        print(f"  Detection Std: {cls.DETECTION_NORMALIZE_STD}")
        print(f"  Recognition Mean: {cls.RECOGNITION_NORMALIZE_MEAN}")
        print(f"  Recognition Std: {cls.RECOGNITION_NORMALIZE_STD}")
        print(f"  Detection Limit Side Length: {cls.DET_LIMIT_SIDE_LEN}")
        print(f"  Detection Limit Type: {cls.DET_LIMIT_TYPE}")
        print(f"  Recognition Image Shape: {cls.REC_IMAGE_SHAPE}")
        print(f"  Recognition Batch Size: {cls.REC_BATCH_SIZE}")

        print("\n[DETECTION]")
        print(f"  Binary Threshold: {cls.DET_THRESH}")
        print(f"  Box Score Threshold: {cls.DET_BOX_THRESH}")
        print(f"  Max Candidates: {cls.DET_MAX_CANDIDATES}")
        print(f"  Unclip Ratio: {cls.DET_UNCLIP_RATIO}")
        print(f"  Min Box Size: {cls.DET_MIN_SIZE}")
        print(f"  Score Mode: {cls.DET_SCORE_MODE}")
        print(f"  Use Dilation: {cls.DET_USE_DILATION}")

        print("\n[RECOGNITION]")
        print(f"  Use Space Character: {cls.REC_USE_SPACE_CHAR}")
        print(f"  Confidence Threshold: {cls.REC_CONFIDENCE_THRESHOLD}")

        print("\n[PIPELINE]")
        print(f"  Device: {cls.DEVICE}")
        print("=" * 80)


# ==========================================================================
# PRESET CONFIGURATIONS
# ==========================================================================


class HighQualityConfig(OCRConfig):
    """
    High quality preset - prioritizes accuracy over speed.
    Use for high-resolution images or when accuracy is critical.
    """

    DET_LIMIT_SIDE_LEN = 1280  # Higher resolution
    DET_THRESH = 0.25  # More sensitive
    DET_BOX_THRESH = 0.75  # Higher confidence requirement
    DET_UNCLIP_RATIO = 1.8  # More expansion
    DET_SCORE_MODE = "slow"  # More accurate scoring
    REC_BATCH_SIZE = 4  # Smaller batches for stability


class FastConfig(OCRConfig):
    """
    Fast preset - prioritizes speed over accuracy.
    Use for real-time applications or when processing many images.
    """

    DET_LIMIT_SIDE_LEN = 640  # Lower resolution
    DET_THRESH = 0.35  # Less sensitive
    DET_BOX_THRESH = 0.65  # Lower confidence requirement
    DET_UNCLIP_RATIO = 1.3  # Less expansion
    DET_MAX_CANDIDATES = 500  # Fewer candidates
    REC_BATCH_SIZE = 10  # Larger batches


class BalancedConfig(OCRConfig):
    """
    Balanced preset - good trade-off between speed and accuracy.
    Use as a starting point for most applications.
    """

    # Uses default OCRConfig values
    pass


class SmallTextConfig(OCRConfig):
    """
    Small text preset - optimized for detecting small text.
    Use for documents with fine print or small fonts.
    """

    DET_LIMIT_SIDE_LEN = 1280  # Higher resolution
    DET_LIMIT_TYPE = "min"  # Ensure minimum resolution
    DET_THRESH = 0.25  # More sensitive
    DET_BOX_THRESH = 0.6  # Lower threshold
    DET_MIN_SIZE = 2  # Allow smaller boxes
    DET_UNCLIP_RATIO = 2.0  # More expansion


class NoisyImageConfig(OCRConfig):
    """
    Noisy image preset - better for low-quality or noisy images.
    Use for scanned documents, photos, or images with artifacts.
    """

    DET_THRESH = 0.35  # Higher to filter noise
    DET_BOX_THRESH = 0.75  # Higher confidence
    DET_USE_DILATION = True  # Connect broken characters
    DET_MIN_SIZE = 5  # Filter small noise
    DET_SCORE_MODE = "slow"  # More accurate scoring


class CustomConfig(OCRConfig):
    DET_LIMIT_SIDE_LEN = 1280
    DET_LIMIT_TYPE = "max"
    DET_THRESH = 0.5
    DET_BOX_THRESH = 0.75
    DET_MAX_CANDIDATES = 1000
    DET_UNCLIP_RATIO = 2
    DET_MIN_SIZE = 4
    DET_SCORE_MODE = "slow"


# ==========================================================================
# CONFIGURATION EXAMPLES
# ==========================================================================

"""
USAGE EXAMPLES:
---------------

1. Using preset configs with SimplePaddleOCR (EASIEST - RECOMMENDED):
    from config_params import HighQualityConfig
    from ocr import SimplePaddleOCR
    
    ocr = SimplePaddleOCR(
        det_model_path="models/...",
        rec_model_path="models/...",
        char_dict_path="dicts/...",
        config_path="config.yaml",
        quality_config=HighQualityConfig  # Just pass it here!
    )

2. Apply preset config globally:
    from config_params import HighQualityConfig
    
    # Apply before creating any OCR instances
    HighQualityConfig.apply()
    
    # Now all OCR instances will use HighQualityConfig
    from ocr import SimplePaddleOCR
    ocr = SimplePaddleOCR(...)

3. Using default configuration:
    from ocr import SimplePaddleOCR
    
    # Don't pass quality_config parameter
    ocr = SimplePaddleOCR(...)  # Uses default OCRConfig values

4. Using custom configuration:
    from config_params import OCRConfig
    
    # Customize specific parameters
    OCRConfig.DET_BOX_THRESH = 0.8
    OCRConfig.DET_UNCLIP_RATIO = 2.0
    
    # Print to verify
    OCRConfig.print_config()
    
    # Then create OCR instance
    from ocr import SimplePaddleOCR
    ocr = SimplePaddleOCR(...)

5. Available preset configurations:
    - HighQualityConfig: Prioritizes accuracy (high resolution, strict thresholds)
    - FastConfig: Prioritizes speed (lower resolution, relaxed thresholds)
    - BalancedConfig: Good trade-off between speed and accuracy (default)
    - SmallTextConfig: Optimized for small text detection
    - NoisyImageConfig: Better for low-quality/noisy images

6. Passing to individual OCR classes (advanced):
    from config_params import OCRConfig
    from ocr import TextDetector
    
    detector = TextDetector(
        model_config,
        device=OCRConfig.DEVICE,
        det_limit_side_len=OCRConfig.DET_LIMIT_SIDE_LEN,
        det_limit_type=OCRConfig.DET_LIMIT_TYPE
    )
    
    # Or use helper methods
    det_params = OCRConfig.get_detection_params()
    postprocess = DBPostProcess(**det_params)
"""
