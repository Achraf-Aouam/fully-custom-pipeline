# Configuration Usage Guide

This guide shows you how to use the preset quality configurations in the simplest way possible.

## Quick Start (Recommended Method)

Just pass the config class directly to `SimplePaddleOCR`:

```python
from config_params import HighQualityConfig
from ocr import SimplePaddleOCR

ocr = SimplePaddleOCR(
    det_model_path="models/Multilingual_PP-OCRv3_det_infer.pth",
    rec_model_path="models/en_PP-OCRv5_rec_infer.pth",
    char_dict_path="dicts/ppocrv5_en_dict.txt",
    config_path="config.yaml",
    device="cuda",
    quality_config=HighQualityConfig  # ✨ That's it!
)
```

## Available Preset Configurations

### 1. **HighQualityConfig** - For Maximum Accuracy

```python
quality_config=HighQualityConfig
```

- Higher resolution (1280px)
- More sensitive detection
- Stricter confidence thresholds
- Slower but more accurate
- **Use for:** High-res images, critical accuracy needs

### 2. **FastConfig** - For Speed

```python
quality_config=FastConfig
```

- Lower resolution (640px)
- Faster processing
- Relaxed thresholds
- Less accurate but very fast
- **Use for:** Real-time apps, batch processing

### 3. **BalancedConfig** - Default Settings

```python
quality_config=BalancedConfig
# Or just omit quality_config parameter
```

- Good balance between speed and accuracy
- **Use for:** Most general use cases

### 4. **SmallTextConfig** - For Small Text

```python
quality_config=SmallTextConfig
```

- Optimized for detecting fine print
- Higher resolution
- More sensitive to small features
- **Use for:** Documents with small fonts

### 5. **NoisyImageConfig** - For Poor Quality Images

```python
quality_config=NoisyImageConfig
```

- Better noise filtering
- Uses morphological operations
- Higher confidence thresholds
- **Use for:** Scanned docs, photos, artifacts

## Alternative Method: Global Config

Apply configuration globally before creating OCR instances:

```python
from config_params import HighQualityConfig

# Apply globally (affects all subsequent OCR instances)
HighQualityConfig.apply()

# Now create OCR - will use HighQualityConfig automatically
from ocr import SimplePaddleOCR
ocr = SimplePaddleOCR(...)
```

## Switching Between Configs

Need different configs for different tasks? Easy!

```python
from config_params import HighQualityConfig, FastConfig
from ocr import SimplePaddleOCR

# High quality OCR for important documents
ocr_accurate = SimplePaddleOCR(
    ...,
    quality_config=HighQualityConfig
)

# Fast OCR for batch processing
ocr_fast = SimplePaddleOCR(
    ...,
    quality_config=FastConfig
)

# Use them independently
results_accurate = ocr_accurate.ocr(important_image)
results_fast = ocr_fast.ocr(batch_image)
```

## Custom Configuration

Want to tweak individual parameters?

```python
from config_params import OCRConfig

# Modify specific parameters
OCRConfig.DET_BOX_THRESH = 0.8  # Higher confidence
OCRConfig.DET_UNCLIP_RATIO = 2.0  # More box expansion

# Print to verify changes
OCRConfig.print_config()

# Create OCR with custom settings
from ocr import SimplePaddleOCR
ocr = SimplePaddleOCR(...)
```

## No Configuration (Use Defaults)

Don't want to use configs? Just don't pass `quality_config`:

```python
from ocr import SimplePaddleOCR

ocr = SimplePaddleOCR(
    det_model_path="models/...",
    rec_model_path="models/...",
    char_dict_path="dicts/...",
    config_path="config.yaml",
    device="cuda"
    # No quality_config = uses built-in defaults
)
```

## Configuration Summary Table

| Config                | Resolution | Speed  | Accuracy              | Best For                    |
| --------------------- | ---------- | ------ | --------------------- | --------------------------- |
| **HighQualityConfig** | 1280px     | Slow   | Highest               | Critical accuracy needs     |
| **BalancedConfig**    | 960px      | Medium | Good                  | General use                 |
| **FastConfig**        | 640px      | Fast   | Lower                 | Batch processing, real-time |
| **SmallTextConfig**   | 1280px     | Slow   | High for small text   | Fine print, small fonts     |
| **NoisyImageConfig**  | 960px      | Medium | High for noisy images | Scanned docs, photos        |

## Key Parameters Affected

Each preset config adjusts these parameters:

- **DET_LIMIT_SIDE_LEN**: Input image size limit
- **DET_THRESH**: Binary threshold for detection
- **DET_BOX_THRESH**: Box confidence threshold
- **DET_UNCLIP_RATIO**: Box expansion ratio
- **DET_SCORE_MODE**: Scoring algorithm ('fast' or 'slow')
- **REC_BATCH_SIZE**: Recognition batch size

See `config_params.py` for detailed parameter descriptions.
