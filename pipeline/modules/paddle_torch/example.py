"""Example usage of the simplified PaddleOCR PyTorch implementation."""

import cv2
from config_params import HighQualityConfig, OCRConfig, FastConfig
from ocr import SimplePaddleOCR


class CustomClass(OCRConfig):
    DET_LIMIT_SIDE_LEN = 1280
    DET_LIMIT_TYPE = "min"
    DET_THRESH = 0.15
    DET_BOX_THRESH = 0.4
    DET_MAX_CANDIDATES = 1200
    DET_SCORE_MODE = "slow"
    DET_USE_DILATION = True


# ============================================================================
# METHOD 1: Pass config directly to SimplePaddleOCR (RECOMMENDED)
# ============================================================================
ocr = SimplePaddleOCR(
    det_model_path="models/Multilingual_PP-OCRv3_det_infer.pth",
    rec_model_path="models/en_PP-OCRv5_rec_infer.pth",
    char_dict_path="dicts/ppocrv5_en_dict.txt",
    config_path="config.yaml",
    device="cpu",
    quality_config=FastConfig,  # Just pass the config class here!
)

# ============================================================================
# METHOD 2: Apply config globally before creating OCR instance (ALTERNATIVE)
# ============================================================================
# from config_params import HighQualityConfig
# HighQualityConfig.apply()  # Apply globally
#
# ocr = SimplePaddleOCR(
#     det_model_path="models/Multilingual_PP-OCRv3_det_infer.pth",
#     rec_model_path="models/en_PP-OCRv5_rec_infer.pth",
#     char_dict_path="dicts/ppocrv5_en_dict.txt",
#     config_path="config.yaml",
#     device="cpu",
# )

# ============================================================================
# Other available configs:
# - FastConfig (for speed)
# - BalancedConfig (default settings)
# - SmallTextConfig (for small text detection)
# - NoisyImageConfig (for low-quality images)
# ============================================================================

# Load image
img_path = "image.png"
img = cv2.imread(img_path)

# Run full OCR pipeline
results = ocr.ocr(img, det=True, rec=True)

# Print results
for box, (text, confidence) in results:
    print(f"Text: {text}")
    print(f"Confidence: {confidence:.4f}")
    print(f"Box: {box}")
    print("-" * 50)

# Detection only
boxes = ocr.detect(img)
print(f"Found {len(boxes)} text regions")

# Recognition only (on pre-cropped images)
# Assuming you have cropped images
cropped_imgs = [img]  # List of cropped text images
texts = ocr.recognize(cropped_imgs)
for text, conf in texts:
    print(f"{text} ({conf:.4f})")
