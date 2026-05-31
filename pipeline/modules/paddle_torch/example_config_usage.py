"""
Example: Using the centralized OCR configuration system

This example demonstrates how to use the optional config_params.py to customize
OCR behavior, and how the system falls back to defaults when config is not used.
"""

import cv2
import numpy as np
from pathlib import Path

# ==========================================================================
# EXAMPLE 1: Using default configuration (no config import)
# ==========================================================================
print("=" * 80)
print("EXAMPLE 1: Using Default Configuration")
print("=" * 80)
print("Not importing config_params - system will use built-in defaults\n")

from ocr import SimplePaddleOCR

# Initialize OCR with defaults
ocr_default = SimplePaddleOCR(
    det_model_path="models/en_PP-OCRv3_det_infer.pth",
    rec_model_path="models/en_PP-OCRv5_rec_infer.pth",
    char_dict_path="dicts/en_dict.txt",
    config_path="config.yaml",
    device="cpu",
)

print("✓ OCR initialized with default parameters")
print("  Detection threshold: 0.3 (default)")
print("  Box threshold: 0.7 (default)")
print("  Unclip ratio: 1.5 (default)")
print()


# ==========================================================================
# EXAMPLE 2: Using preset configurations
# ==========================================================================
print("=" * 80)
print("EXAMPLE 2: Using Preset Configurations")
print("=" * 80)

from config_params import HighQualityConfig, FastConfig, SmallTextConfig

# High Quality preset
print("\nHigh Quality Configuration:")
print(f"  Detection limit: {HighQualityConfig.DET_LIMIT_SIDE_LEN}")
print(f"  Binary threshold: {HighQualityConfig.DET_THRESH}")
print(f"  Box threshold: {HighQualityConfig.DET_BOX_THRESH}")
print(f"  Unclip ratio: {HighQualityConfig.DET_UNCLIP_RATIO}")

# Fast preset
print("\nFast Configuration:")
print(f"  Detection limit: {FastConfig.DET_LIMIT_SIDE_LEN}")
print(f"  Binary threshold: {FastConfig.DET_THRESH}")
print(f"  Box threshold: {FastConfig.DET_BOX_THRESH}")
print(f"  Max candidates: {FastConfig.DET_MAX_CANDIDATES}")

# Small text preset
print("\nSmall Text Configuration:")
print(f"  Detection limit: {SmallTextConfig.DET_LIMIT_SIDE_LEN}")
print(f"  Limit type: {SmallTextConfig.DET_LIMIT_TYPE}")
print(f"  Binary threshold: {SmallTextConfig.DET_THRESH}")
print(f"  Min box size: {SmallTextConfig.DET_MIN_SIZE}")
print()


# ==========================================================================
# EXAMPLE 3: Custom configuration
# ==========================================================================
print("=" * 80)
print("EXAMPLE 3: Using Custom Configuration")
print("=" * 80)

from config_params import OCRConfig

# Customize parameters
print("\nCustomizing OCR parameters...")
OCRConfig.DET_BOX_THRESH = 0.8  # Higher confidence requirement
OCRConfig.DET_UNCLIP_RATIO = 2.0  # More expansion
OCRConfig.DET_LIMIT_SIDE_LEN = 1280  # Higher resolution

print(f"  Box threshold: {OCRConfig.DET_BOX_THRESH}")
print(f"  Unclip ratio: {OCRConfig.DET_UNCLIP_RATIO}")
print(f"  Detection limit: {OCRConfig.DET_LIMIT_SIDE_LEN}")

# Initialize OCR with custom config
from ocr import TextDetector, TextRecognizer
import yaml

# Load architecture configs
with open("config.yaml", "r") as f:
    configs = yaml.safe_load(f)

# Create detector with config
detector = TextDetector(
    configs["en_PP-OCRv3_det_infer"],
    device=OCRConfig.DEVICE,
    det_limit_side_len=OCRConfig.DET_LIMIT_SIDE_LEN,
    det_limit_type=OCRConfig.DET_LIMIT_TYPE,
    thresh=OCRConfig.DET_THRESH,
    box_thresh=OCRConfig.DET_BOX_THRESH,
    max_candidates=OCRConfig.DET_MAX_CANDIDATES,
    unclip_ratio=OCRConfig.DET_UNCLIP_RATIO,
)
detector.load_weights("models/en_PP-OCRv3_det_infer.pth")

print("\n✓ Detector initialized with custom configuration")


# ==========================================================================
# EXAMPLE 4: Helper methods
# ==========================================================================
print("\n" + "=" * 80)
print("EXAMPLE 4: Using Helper Methods")
print("=" * 80)

# Get all detection parameters as a dictionary
det_params = OCRConfig.get_detection_params()
print("\nDetection parameters:")
for key, value in det_params.items():
    print(f"  {key}: {value}")

# Get preprocessing parameters
preproc_params = OCRConfig.get_detection_preprocessing_params()
print("\nPreprocessing parameters:")
for key, value in preproc_params.items():
    print(f"  {key}: {value}")


# ==========================================================================
# EXAMPLE 5: Print full configuration
# ==========================================================================
print("\n" + "=" * 80)
print("EXAMPLE 5: Print Full Configuration")
print("=" * 80)

OCRConfig.print_config()


# ==========================================================================
# EXAMPLE 6: Using configuration with different scenarios
# ==========================================================================
print("\n" + "=" * 80)
print("EXAMPLE 6: Scenario-Based Configuration")
print("=" * 80)


def configure_for_scanned_documents():
    """Configuration for high-quality scanned documents."""
    OCRConfig.DET_LIMIT_SIDE_LEN = 1280
    OCRConfig.DET_THRESH = 0.25
    OCRConfig.DET_BOX_THRESH = 0.75
    OCRConfig.DET_UNCLIP_RATIO = 1.5
    print("✓ Configured for scanned documents (high quality)")


def configure_for_photos():
    """Configuration for photos with potential noise."""
    OCRConfig.DET_THRESH = 0.35
    OCRConfig.DET_BOX_THRESH = 0.75
    OCRConfig.DET_USE_DILATION = True
    OCRConfig.DET_MIN_SIZE = 5
    print("✓ Configured for photos (noisy images)")


def configure_for_real_time():
    """Configuration for real-time processing."""
    OCRConfig.DET_LIMIT_SIDE_LEN = 640
    OCRConfig.DET_THRESH = 0.35
    OCRConfig.DET_BOX_THRESH = 0.65
    OCRConfig.DET_MAX_CANDIDATES = 500
    OCRConfig.REC_BATCH_SIZE = 10
    print("✓ Configured for real-time processing (fast)")


def configure_for_small_text():
    """Configuration for documents with small fonts."""
    OCRConfig.DET_LIMIT_SIDE_LEN = 1280
    OCRConfig.DET_LIMIT_TYPE = "min"
    OCRConfig.DET_THRESH = 0.25
    OCRConfig.DET_BOX_THRESH = 0.6
    OCRConfig.DET_MIN_SIZE = 2
    OCRConfig.DET_UNCLIP_RATIO = 2.0
    print("✓ Configured for small text detection")


print("\nAvailable scenario configurations:")
print("  1. Scanned documents")
configure_for_scanned_documents()
print("\n  2. Photos (noisy)")
configure_for_photos()
print("\n  3. Real-time processing")
configure_for_real_time()
print("\n  4. Small text")
configure_for_small_text()


# ==========================================================================
# EXAMPLE 7: Processing an image with custom config
# ==========================================================================
print("\n" + "=" * 80)
print("EXAMPLE 7: Processing Image with Custom Configuration")
print("=" * 80)

# Reset to high-quality config
configure_for_scanned_documents()

# Check if image exists
if Path("image.png").exists():
    print("\nProcessing image.png...")

    # Load image
    img = cv2.imread("image.png")

    # Initialize OCR with current config
    ocr = SimplePaddleOCR(
        det_model_path="models/en_PP-OCRv3_det_infer.pth",
        rec_model_path="models/en_PP-OCRv5_rec_infer.pth",
        char_dict_path="dicts/ppocrv5_en_dict.txt",
        config_path="config.yaml",
        device="cpu",
    )

    # Run OCR
    results = ocr.ocr(img)

    print(f"\n✓ Detected {len(results)} text regions")
    print("\nResults:")
    for i, (box, (text, conf)) in enumerate(results, 1):
        print(f"  {i}. '{text}' (confidence: {conf:.4f})")
else:
    print("\n⚠ image.png not found - skipping image processing example")


# ==========================================================================
# EXAMPLE 8: Comparing different configurations
# ==========================================================================
print("\n" + "=" * 80)
print("EXAMPLE 8: Comparing Configurations")
print("=" * 80)

print("\nComparison of key parameters across presets:\n")
print(
    f"{'Parameter':<25} {'Default':<12} {'Fast':<12} {'HighQuality':<12} {'SmallText':<12}"
)
print("-" * 80)

from config_params import OCRConfig as DefaultConfig

params = [
    ("DET_LIMIT_SIDE_LEN", "pixels"),
    ("DET_THRESH", ""),
    ("DET_BOX_THRESH", ""),
    ("DET_UNCLIP_RATIO", ""),
    ("DET_MIN_SIZE", "pixels"),
    ("REC_BATCH_SIZE", "images"),
]

for param, unit in params:
    default_val = getattr(DefaultConfig, param)
    fast_val = getattr(FastConfig, param)
    hq_val = getattr(HighQualityConfig, param)
    small_val = getattr(SmallTextConfig, param)

    print(
        f"{param:<25} {str(default_val):<12} {str(fast_val):<12} {str(hq_val):<12} {str(small_val):<12}"
    )


# ==========================================================================
# Summary
# ==========================================================================
print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)
print(
    """
The configuration system provides:

1. **Optional Configuration**: Works with or without config_params.py
   - If config_params is not imported, uses built-in defaults
   - If config_params is imported, uses configured values

2. **Multiple Ways to Configure**:
   - Use preset configurations (FastConfig, HighQualityConfig, etc.)
   - Customize individual parameters (OCRConfig.DET_THRESH = 0.8)
   - Pass parameters directly to constructors
   - Use helper methods to get grouped parameters

3. **Well-Documented Parameters**:
   - Each parameter has clear comments explaining its purpose
   - Effects on performance and accuracy are documented
   - Recommended ranges and values provided

4. **Flexible Usage**:
   - Configure globally or per-instance
   - Mix preset configurations with custom adjustments
   - Easy to switch between different scenarios

5. **No Breaking Changes**:
   - Existing code continues to work without modification
   - Configuration is completely optional
   - Backward compatible with all existing code

For more details, see config_params.py
"""
)

print("=" * 80)
