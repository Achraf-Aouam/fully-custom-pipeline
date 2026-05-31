# Simplified PaddleOCR PyTorch Implementation

This is a streamlined PyTorch implementation of PaddleOCR focused on **English and French** text recognition only.

## Supported Models

### Detection Models

- `Multilingual_PP-OCRv3_det_infer.pth` - Multilingual detection (includes French)
- `en_PP-OCRv3_det_infer.pth` - English-optimized detection

Both use: **MobileNetV3 (large, scale=0.5) + RSEFPN + DBHead**

### Recognition Model

- `en_PP-OCRv5_rec_infer.pth` - English/Latin characters (438 characters)

Uses: **PPLCNetV3 (scale=0.95) + MultiHead (SVTR + NRTR)**

## Architecture Components

### Required Backbones (2 files)

- `det_mobilenet_v3.py` - For text detection
- `rec_lcnetv3.py` - For text recognition

### Required Necks (2 files)

- `db_fpn.py` - RSEFPN for detection
- `rnn.py` - SVTR encoder for recognition

### Required Heads (2 files)

- `det_db_head.py` - Detection output
- `rec_multi_head.py` - Recognition output (CTC + NRTR)

## Usage

```python
from paddle_torch import SimplePaddleOCR

# Initialize OCR
ocr = SimplePaddleOCR(
    det_model_path="Multilingual_PP-OCRv3_det_infer.pth",
    rec_model_path="en_PP-OCRv5_rec_infer.pth",
    device='cuda'  # or 'cpu'
)

# Run OCR
results = ocr.ocr(image)
# Returns: [(box, (text, confidence)), ...]

# Detection only
boxes = ocr.detect(image)

# Recognition only (on cropped images)
texts = ocr.recognize(cropped_images)
```

## File Structure

```
paddle_torch/
├── README.md
├── config.yaml              # Model architecture definitions
├── base_model.py           # Core model builder
├── ocr.py                  # Main OCR interface
│
├── backbones/
│   ├── __init__.py
│   ├── det_mobilenet_v3.py
│   └── rec_lcnetv3.py
│
├── necks/
│   ├── __init__.py
│   ├── db_fpn.py
│   └── rnn.py
│
├── heads/
│   ├── __init__.py
│   ├── det_db_head.py
│   └── rec_multi_head.py
│
├── preprocessing/
│   ├── __init__.py
│   └── operators.py
│
├── postprocessing/
│   ├── __init__.py
│   ├── det_postprocess.py
│   └── rec_postprocess.py
│
└── utils/
    ├── __init__.py
    └── common.py
```

## Differences from Full MinerU Implementation

1. **Only 2 backbones** instead of 7
2. **No Chinese/Japanese/Korean** language support
3. **No v4 models** - only v3 (det) and v5 (rec)
4. **Simplified config** - removed unused architectures
5. **Direct model loading** - no auto-download, manual paths
6. **~50% fewer files** - removed unused components

## Dependencies

```
torch>=1.9.0
numpy
opencv-python
pyyaml
```
