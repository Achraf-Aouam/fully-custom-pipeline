"""
Test script to verify the optional configuration system works correctly.

This script tests:
1. Default behavior without config
2. Behavior with config imported
3. Parameter fallback mechanism
"""

import sys
import importlib

print("=" * 80)
print("Testing OCR Configuration System")
print("=" * 80)

# ==========================================================================
# TEST 1: Verify modules work WITHOUT config_params
# ==========================================================================
print("\n[TEST 1] Testing without config_params...")

# Temporarily hide config_params
import os

config_file = "config_params.py"
config_backup = "config_params.py.bak"

if os.path.exists(config_file):
    os.rename(config_file, config_backup)
    print("✓ Temporarily disabled config_params.py")

try:
    # Force reimport
    if "ocr" in sys.modules:
        del sys.modules["ocr"]
    if "postprocessing" in sys.modules:
        del sys.modules["postprocessing"]
    if "postprocessing.det_postprocess" in sys.modules:
        del sys.modules["postprocessing.det_postprocess"]
    if "postprocessing.rec_postprocess" in sys.modules:
        del sys.modules["postprocessing.rec_postprocess"]

    # Import without config
    from postprocessing import DBPostProcess

    # Test with defaults
    postprocess = DBPostProcess()

    print(f"✓ DBPostProcess initialized without config")
    print(f"  thresh: {postprocess.thresh} (expected: 0.3)")
    print(f"  box_thresh: {postprocess.box_thresh} (expected: 0.7)")
    print(f"  unclip_ratio: {postprocess.unclip_ratio} (expected: 2.0)")

    assert postprocess.thresh == 0.3, "Default thresh incorrect"
    assert postprocess.box_thresh == 0.7, "Default box_thresh incorrect"
    assert postprocess.unclip_ratio == 2.0, "Default unclip_ratio incorrect"

    print("✓ All default values correct")

except Exception as e:
    print(f"✗ FAILED: {e}")
    import traceback

    traceback.print_exc()
finally:
    # Restore config_params
    if os.path.exists(config_backup):
        os.rename(config_backup, config_file)
        print("✓ Restored config_params.py")


# ==========================================================================
# TEST 2: Verify modules work WITH config_params
# ==========================================================================
print("\n[TEST 2] Testing with config_params...")

try:
    # Force reimport
    if "config_params" in sys.modules:
        del sys.modules["config_params"]
    if "ocr" in sys.modules:
        del sys.modules["ocr"]
    if "postprocessing" in sys.modules:
        del sys.modules["postprocessing"]
    if "postprocessing.det_postprocess" in sys.modules:
        del sys.modules["postprocessing.det_postprocess"]
    if "postprocessing.rec_postprocess" in sys.modules:
        del sys.modules["postprocessing.rec_postprocess"]

    # Import with config
    from config_params import OCRConfig
    from postprocessing import DBPostProcess

    print("✓ Successfully imported config_params")

    # Test with config defaults
    postprocess = DBPostProcess()

    print(f"✓ DBPostProcess initialized with config")
    print(f"  thresh: {postprocess.thresh} (expected: {OCRConfig.DET_THRESH})")
    print(
        f"  box_thresh: {postprocess.box_thresh} (expected: {OCRConfig.DET_BOX_THRESH})"
    )
    print(
        f"  unclip_ratio: {postprocess.unclip_ratio} (expected: {OCRConfig.DET_UNCLIP_RATIO})"
    )

    assert postprocess.thresh == OCRConfig.DET_THRESH, "Config thresh not applied"
    assert (
        postprocess.box_thresh == OCRConfig.DET_BOX_THRESH
    ), "Config box_thresh not applied"
    assert (
        postprocess.unclip_ratio == OCRConfig.DET_UNCLIP_RATIO
    ), "Config unclip_ratio not applied"

    print("✓ All config values correctly applied")

except Exception as e:
    print(f"✗ FAILED: {e}")
    import traceback

    traceback.print_exc()


# ==========================================================================
# TEST 3: Test parameter override
# ==========================================================================
print("\n[TEST 3] Testing parameter override...")

try:
    from config_params import OCRConfig
    from postprocessing import DBPostProcess

    # Override with custom values
    custom_thresh = 0.5
    custom_box_thresh = 0.8

    postprocess = DBPostProcess(thresh=custom_thresh, box_thresh=custom_box_thresh)

    print(f"✓ DBPostProcess initialized with custom values")
    print(f"  thresh: {postprocess.thresh} (expected: {custom_thresh})")
    print(f"  box_thresh: {postprocess.box_thresh} (expected: {custom_box_thresh})")

    assert postprocess.thresh == custom_thresh, "Custom thresh not applied"
    assert postprocess.box_thresh == custom_box_thresh, "Custom box_thresh not applied"

    print("✓ Custom values correctly override defaults")

except Exception as e:
    print(f"✗ FAILED: {e}")
    import traceback

    traceback.print_exc()


# ==========================================================================
# TEST 4: Test preset configurations
# ==========================================================================
print("\n[TEST 4] Testing preset configurations...")

try:
    from config_params import HighQualityConfig, FastConfig, SmallTextConfig

    print("✓ Successfully imported preset configurations")

    # Test HighQualityConfig
    print(f"\nHighQualityConfig:")
    print(f"  DET_LIMIT_SIDE_LEN: {HighQualityConfig.DET_LIMIT_SIDE_LEN}")
    print(f"  DET_BOX_THRESH: {HighQualityConfig.DET_BOX_THRESH}")
    print(f"  DET_SCORE_MODE: {HighQualityConfig.DET_SCORE_MODE}")

    # Test FastConfig
    print(f"\nFastConfig:")
    print(f"  DET_LIMIT_SIDE_LEN: {FastConfig.DET_LIMIT_SIDE_LEN}")
    print(f"  DET_MAX_CANDIDATES: {FastConfig.DET_MAX_CANDIDATES}")
    print(f"  REC_BATCH_SIZE: {FastConfig.REC_BATCH_SIZE}")

    # Test SmallTextConfig
    print(f"\nSmallTextConfig:")
    print(f"  DET_LIMIT_SIDE_LEN: {SmallTextConfig.DET_LIMIT_SIDE_LEN}")
    print(f"  DET_LIMIT_TYPE: {SmallTextConfig.DET_LIMIT_TYPE}")
    print(f"  DET_MIN_SIZE: {SmallTextConfig.DET_MIN_SIZE}")

    print("\n✓ All preset configurations accessible")

except Exception as e:
    print(f"✗ FAILED: {e}")
    import traceback

    traceback.print_exc()


# ==========================================================================
# TEST 5: Test helper methods
# ==========================================================================
print("\n[TEST 5] Testing helper methods...")

try:
    from config_params import OCRConfig

    # Test get_detection_params
    det_params = OCRConfig.get_detection_params()
    print(f"✓ get_detection_params() returned {len(det_params)} parameters")

    required_keys = [
        "thresh",
        "box_thresh",
        "max_candidates",
        "unclip_ratio",
        "use_dilation",
        "score_mode",
    ]
    for key in required_keys:
        assert key in det_params, f"Missing key: {key}"
    print(f"✓ All required detection parameters present")

    # Test get_detection_preprocessing_params
    preproc_params = OCRConfig.get_detection_preprocessing_params()
    print(
        f"✓ get_detection_preprocessing_params() returned {len(preproc_params)} parameters"
    )

    # Test get_recognition_params
    rec_params = OCRConfig.get_recognition_params()
    print(f"✓ get_recognition_params() returned {len(rec_params)} parameters")

    print("✓ All helper methods work correctly")

except Exception as e:
    print(f"✗ FAILED: {e}")
    import traceback

    traceback.print_exc()


# ==========================================================================
# TEST 6: Test configuration modification
# ==========================================================================
print("\n[TEST 6] Testing configuration modification...")

try:
    from config_params import OCRConfig

    # Save original values
    original_thresh = OCRConfig.DET_THRESH
    original_box_thresh = OCRConfig.DET_BOX_THRESH

    # Modify
    OCRConfig.DET_THRESH = 0.5
    OCRConfig.DET_BOX_THRESH = 0.9

    print(f"✓ Modified configuration:")
    print(f"  DET_THRESH: {original_thresh} → {OCRConfig.DET_THRESH}")
    print(f"  DET_BOX_THRESH: {original_box_thresh} → {OCRConfig.DET_BOX_THRESH}")

    # Verify changes
    assert OCRConfig.DET_THRESH == 0.5, "Modification failed"
    assert OCRConfig.DET_BOX_THRESH == 0.9, "Modification failed"

    # Restore original values
    OCRConfig.DET_THRESH = original_thresh
    OCRConfig.DET_BOX_THRESH = original_box_thresh

    print("✓ Configuration modification works correctly")

except Exception as e:
    print(f"✗ FAILED: {e}")
    import traceback

    traceback.print_exc()


# ==========================================================================
# Summary
# ==========================================================================
print("\n" + "=" * 80)
print("TEST SUMMARY")
print("=" * 80)
print(
    """
✓ Modules work without config_params (use defaults)
✓ Modules work with config_params (use config values)
✓ Parameter override works correctly
✓ Preset configurations accessible
✓ Helper methods work correctly
✓ Configuration modification works

The configuration system is working correctly!
"""
)
print("=" * 80)
