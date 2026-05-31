"""
Test script for the simplified PaddleOCR PyTorch implementation.
Tests model loading and architecture building without running inference.
"""

import sys
from pathlib import Path
import yaml
import pytest

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))


def _load_configs():
    config_path = Path(__file__).parent / "config.yaml"
    with open(config_path, "r") as f:
        configs = yaml.safe_load(f)
    return configs


@pytest.fixture
def configs():
    return _load_configs()


def test_config_loading(configs):
    """Test that config file can be loaded."""
    print("=" * 60)
    print("TEST 1: Config Loading")
    print("=" * 60)
    print(f"✓ Loaded {len(configs)} model configurations:")
    for name in configs.keys():
        print(f"  - {name}")
    print()
    assert configs


def test_imports():
    """Test that all modules can be imported."""
    print("=" * 60)
    print("TEST 2: Module Imports")
    print("=" * 60)

    try:
        from ocr import (
            SimplePaddleOCR,
            TextDetector,
            TextRecognizer,
            BaseOCR,
        )
        from base_model import BaseModel

        print("✓ Main classes imported successfully")

        from backbones import MobileNetV3, PPLCNetV3

        print("✓ Backbones imported successfully")

        from necks import RSEFPN, SequenceEncoder

        print("✓ Necks imported successfully")

        from heads import DBHead, MultiHead, CTCHead

        print("✓ Heads imported successfully")

        from preprocessing import NormalizeImage, ToCHWImage, DetResizeForTest

        print("✓ Preprocessing imported successfully")

        from postprocessing import DBPostProcess, CTCLabelDecode

        print("✓ Postprocessing imported successfully")

        print()
    except Exception as e:
        print(f"✗ Import failed: {e}")
        import traceback

        traceback.print_exc()
        pytest.fail(str(e))


def test_model_building(configs):
    """Test that models can be built from configs."""
    print("=" * 60)
    print("TEST 3: Model Architecture Building")
    print("=" * 60)

    try:
        from base_model import BaseModel

        # Test detection model
        det_config = configs["en_PP-OCRv3_det_infer"].copy()
        print(f"\nBuilding detection model: en_PP-OCRv3_det_infer")
        print(f"  Backbone: {det_config['Backbone']['name']}")
        print(f"  Neck: {det_config['Neck']['name']}")
        print(f"  Head: {det_config['Head']['name']}")

        det_model = BaseModel(det_config)
        print("✓ Detection model built successfully")

        # Count parameters
        total_params = sum(p.numel() for p in det_model.parameters())
        print(f"  Total parameters: {total_params:,}")

        # Test recognition model
        rec_config = configs["en_PP-OCRv5_rec_infer"].copy()
        print(f"\nBuilding recognition model: en_PP-OCRv5_rec_infer")
        print(f"  Backbone: {rec_config['Backbone']['name']}")
        print(f"  Head: {rec_config['Head']['name']}")

        rec_model = BaseModel(rec_config, out_channels=438)
        print("✓ Recognition model built successfully")

        total_params = sum(p.numel() for p in rec_model.parameters())
        print(f"  Total parameters: {total_params:,}")

        print()
    except Exception as e:
        print(f"✗ Model building failed: {e}")
        import traceback

        traceback.print_exc()
        pytest.fail(str(e))


def test_detector_init():
    """Test TextDetector initialization."""
    print("=" * 60)
    print("TEST 4: TextDetector Initialization")
    print("=" * 60)

    try:
        import yaml
        from ocr import TextDetector

        config_path = Path(__file__).parent / "config.yaml"
        with open(config_path, "r") as f:
            configs = yaml.safe_load(f)

        det_config = configs["en_PP-OCRv3_det_infer"]
        detector = TextDetector(det_config, device="cpu")
        print("✓ TextDetector initialized successfully")
        print(f"  Device: {detector.device}")
        print(f"  Limit side len: {detector.det_limit_side_len}")
        print(f"  Preprocessing ops: {len(detector.preprocess_ops)}")
        print()
    except Exception as e:
        print(f"✗ TextDetector initialization failed: {e}")
        import traceback

        traceback.print_exc()
        pytest.fail(str(e))


def test_recognizer_init():
    """Test TextRecognizer initialization."""
    print("=" * 60)
    print("TEST 5: TextRecognizer Initialization")
    print("=" * 60)

    try:
        import yaml
        from ocr import TextRecognizer

        config_path = Path(__file__).parent / "config.yaml"
        with open(config_path, "r") as f:
            configs = yaml.safe_load(f)

        # Create a dummy character dict for testing
        dummy_dict_path = Path(__file__).parent / "dummy_dict.txt"
        with open(dummy_dict_path, "w", encoding="utf-8") as f:
            for i in range(438):
                f.write(f"char{i}\n")

        rec_config = configs["en_PP-OCRv5_rec_infer"]
        recognizer = TextRecognizer(rec_config, str(dummy_dict_path), device="cpu")
        print("✓ TextRecognizer initialized successfully")
        print(f"  Device: {recognizer.device}")
        print(f"  Image shape: {recognizer.rec_image_shape}")
        print(f"  Preprocessing ops: {len(recognizer.preprocess_ops)}")

        # Cleanup
        dummy_dict_path.unlink()
        print()
    except Exception as e:
        print(f"✗ TextRecognizer initialization failed: {e}")
        import traceback

        traceback.print_exc()
        pytest.fail(str(e))


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("SIMPLIFIED PADDLEOCR PYTORCH - ARCHITECTURE TESTS")
    print("=" * 60 + "\n")

    results = []

    # Test 1: Config loading
    configs = test_config_loading()
    results.append(configs is not None)

    # Test 2: Imports
    results.append(test_imports())

    # Test 3: Model building
    if configs:
        results.append(test_model_building(configs))
    else:
        print("Skipping model building test (config loading failed)")
        results.append(False)

    # Test 4: Detector init
    results.append(test_detector_init())

    # Test 5: Recognizer init
    results.append(test_recognizer_init())

    # Summary
    print("=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    passed = sum(results)
    total = len(results)
    print(f"Passed: {passed}/{total}")

    if passed == total:
        print("\n✓ ALL TESTS PASSED!")
        print("\nThe simplified PaddleOCR PyTorch implementation is ready to use.")
        print("\nNext steps:")
        print("  1. Place your .pth model files in a 'models/' directory")
        print("  2. Place character dictionary in 'dicts/' directory")
        print("  3. Use the SimplePaddleOCR class to run inference")
        print("\nSee example.py for usage examples.")
    else:
        print(f"\n✗ {total - passed} TEST(S) FAILED")
        print("\nPlease fix the issues before using the implementation.")

    print("=" * 60 + "\n")

    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
