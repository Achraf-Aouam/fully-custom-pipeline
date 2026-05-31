# OCR Configuration System

## Overview

This OCR pipeline now includes a **centralized, optional configuration system** that allows you to easily tweak all detection, recognition, preprocessing, and postprocessing parameters from a single location.

## Key Features

✅ **Optional** - Works with or without configuration  
✅ **Centralized** - All parameters in one file (`config_params.py`)  
✅ **Well-Documented** - Each parameter has detailed comments  
✅ **Preset Configurations** - Ready-to-use presets for common scenarios  
✅ **Backward Compatible** - Existing code works without changes  
✅ **No Breaking Changes** - Configuration is completely opt-in

---

## Quick Start

### Method 1: Use Defaults (No Configuration)

Simply use the OCR as before - it will use built-in default values:

```python
from ocr import SimplePaddleOCR

ocr = SimplePaddleOCR(
    det_model_path="models/en_PP-OCRv3_det_infer.pth",
    rec_model_path="models/en_PP-OCRv5_rec_infer.pth",
    char_dict_path="dicts/en_dict.txt",
    config_path="config.yaml"
)

results = ocr.ocr(img)
```

### Method 2: Use Preset Configurations

Choose a preset that matches your use case:

```python
from config_params import HighQualityConfig  # or FastConfig, SmallTextConfig, etc.
from ocr import SimplePaddleOCR

# The configuration is automatically used by all OCR components
ocr = SimplePaddleOCR(
    det_model_path="models/en_PP-OCRv3_det_infer.pth",
    rec_model_path="models/en_PP-OCRv5_rec_infer.pth",
    char_dict_path="dicts/en_dict.txt",
    config_path="config.yaml"
)

results = ocr.ocr(img)
```

### Method 3: Custom Configuration

Customize specific parameters:

```python
from config_params import OCRConfig
from ocr import SimplePaddleOCR

# Customize parameters
OCRConfig.DET_BOX_THRESH = 0.8      # Higher confidence threshold
OCRConfig.DET_UNCLIP_RATIO = 2.0    # More box expansion
OCRConfig.DET_LIMIT_SIDE_LEN = 1280 # Higher resolution

ocr = SimplePaddleOCR(
    det_model_path="models/en_PP-OCRv3_det_infer.pth",
    rec_model_path="models/en_PP-OCRv5_rec_infer.pth",
    char_dict_path="dicts/en_dict.txt",
    config_path="config.yaml"
)

results = ocr.ocr(img)
```

### Method 4: Pass Parameters Directly

Override configuration for specific instances:

```python
from ocr import TextDetector

detector = TextDetector(
    model_config,
    device='cuda',
    det_limit_side_len=1280,
    thresh=0.25,
    box_thresh=0.8,
    unclip_ratio=2.0
)
```

---

## Available Parameters

### 🔍 Detection Parameters

| Parameter            | Default | Range          | Description                                                                                                                                  |
| -------------------- | ------- | -------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `DET_THRESH`         | 0.3     | 0.0-1.0        | Binary threshold for detection probability map. **Lower** = more sensitive (more detections), **Higher** = more selective (fewer detections) |
| `DET_BOX_THRESH`     | 0.7     | 0.0-1.0        | Minimum confidence for a box to be kept. **Lower** = more boxes (may include false positives), **Higher** = fewer high-confidence boxes      |
| `DET_MAX_CANDIDATES` | 1000    | 1-∞            | Maximum number of text box candidates. **Higher** = can detect more regions but slower                                                       |
| `DET_UNCLIP_RATIO`   | 1.5     | 1.0-3.0        | Box expansion factor. **Lower** = tighter boxes, **Higher** = bigger boxes with more context                                                 |
| `DET_MIN_SIZE`       | 3       | 1-∞            | Minimum box side length in pixels. **Higher** = filters small detections more aggressively                                                   |
| `DET_SCORE_MODE`     | 'fast'  | 'fast', 'slow' | Score calculation method. **'fast'** = faster but approximate, **'slow'** = more accurate                                                    |
| `DET_USE_DILATION`   | False   | True/False     | Apply morphological dilation. **True** = helps connect broken characters (good for noisy images)                                             |
| `DET_LIMIT_SIDE_LEN` | 960     | 320-2048       | Resize limit for input images. **Higher** = better for small text but slower, **Lower** = faster but may miss small text                     |
| `DET_LIMIT_TYPE`     | 'max'   | 'max', 'min'   | How to apply resize limit. **'max'** = limit longest side, **'min'** = limit shortest side                                                   |

### 📝 Recognition Parameters

| Parameter                  | Default      | Description                                                                                         |
| -------------------------- | ------------ | --------------------------------------------------------------------------------------------------- |
| `REC_IMAGE_SHAPE`          | (3, 48, 320) | Target shape for recognition input (C, H, W). Height affects clarity, width affects max text length |
| `REC_BATCH_SIZE`           | 6            | Number of text regions processed simultaneously. **Higher** = faster but more memory                |
| `REC_USE_SPACE_CHAR`       | True         | Whether to recognize space characters between words                                                 |
| `REC_CONFIDENCE_THRESHOLD` | 0.0          | Minimum confidence for recognition results. Set > 0 to filter low-confidence results                |

### 🎨 Preprocessing Parameters

| Parameter                    | Default               | Description                                        |
| ---------------------------- | --------------------- | -------------------------------------------------- |
| `NORMALIZE_SCALE`            | 1.0/255.0             | Scale factor for pixel normalization (0-255 → 0-1) |
| `DETECTION_NORMALIZE_MEAN`   | [0.485, 0.456, 0.406] | ImageNet normalization means for detection         |
| `DETECTION_NORMALIZE_STD`    | [0.229, 0.224, 0.225] | ImageNet normalization stds for detection          |
| `RECOGNITION_NORMALIZE_MEAN` | [0.5, 0.5, 0.5]       | Normalization means for recognition                |
| `RECOGNITION_NORMALIZE_STD`  | [0.5, 0.5, 0.5]       | Normalization stds for recognition                 |

---

## Preset Configurations

### 🎯 `BalancedConfig` (Default)

Good trade-off between speed and accuracy. Use as a starting point.

```python
from config_params import BalancedConfig
```

### 🏆 `HighQualityConfig`

Prioritizes accuracy over speed. Best for high-resolution images.

- Higher resolution (1280)
- More sensitive detection (thresh=0.25)
- Higher confidence requirement (box_thresh=0.75)
- More accurate scoring (score_mode='slow')

```python
from config_params import HighQualityConfig
```

### ⚡ `FastConfig`

Prioritizes speed over accuracy. Best for real-time or batch processing.

- Lower resolution (640)
- Less sensitive (thresh=0.35)
- Lower confidence requirement (box_thresh=0.65)
- Fewer candidates (max_candidates=500)
- Larger batches (batch_size=10)

```python
from config_params import FastConfig
```

### 🔬 `SmallTextConfig`

Optimized for detecting small text and fine print.

- Higher resolution (1280)
- Minimum resolution ensured (limit_type='min')
- More sensitive (thresh=0.25, box_thresh=0.6)
- Allows smaller boxes (min_size=2)
- More expansion (unclip_ratio=2.0)

```python
from config_params import SmallTextConfig
```

### 📷 `NoisyImageConfig`

Better for low-quality, scanned, or noisy images.

- Higher thresholds to filter noise (thresh=0.35, box_thresh=0.75)
- Dilation enabled (helps connect broken characters)
- Filters small noise (min_size=5)
- More accurate scoring (score_mode='slow')

```python
from config_params import NoisyImageConfig
```

---

## Common Use Cases

### 1. High-Quality Scanned Documents

```python
from config_params import OCRConfig

OCRConfig.DET_LIMIT_SIDE_LEN = 1280
OCRConfig.DET_THRESH = 0.25
OCRConfig.DET_BOX_THRESH = 0.75
OCRConfig.DET_UNCLIP_RATIO = 1.5
```

**Why?** High resolution preserves text clarity, lower thresh catches all text, higher box_thresh ensures quality.

### 2. Photos with Background Noise

```python
from config_params import NoisyImageConfig
# or manually:
OCRConfig.DET_THRESH = 0.35        # Filter noise
OCRConfig.DET_BOX_THRESH = 0.75    # High confidence
OCRConfig.DET_USE_DILATION = True  # Connect broken chars
OCRConfig.DET_MIN_SIZE = 5         # Filter small noise
```

**Why?** Higher thresholds filter out background noise, dilation helps with degraded text.

### 3. Real-Time Processing

```python
from config_params import FastConfig
# or manually:
OCRConfig.DET_LIMIT_SIDE_LEN = 640
OCRConfig.DET_MAX_CANDIDATES = 500
OCRConfig.REC_BATCH_SIZE = 10
```

**Why?** Lower resolution and fewer candidates speed up detection, larger batches speed up recognition.

### 4. Small Text / Fine Print

```python
from config_params import SmallTextConfig
# or manually:
OCRConfig.DET_LIMIT_SIDE_LEN = 1280
OCRConfig.DET_LIMIT_TYPE = 'min'
OCRConfig.DET_THRESH = 0.25
OCRConfig.DET_MIN_SIZE = 2
OCRConfig.DET_UNCLIP_RATIO = 2.0
```

**Why?** High resolution preserves small text, more expansion captures full words, allows smaller boxes.

### 5. Conservative Detection (Few False Positives)

```python
OCRConfig.DET_BOX_THRESH = 0.85    # Very high confidence
OCRConfig.DET_THRESH = 0.35        # Higher threshold
OCRConfig.DET_MIN_SIZE = 5         # Filter small detections
```

**Why?** High thresholds reduce false positives at the cost of potentially missing some text.

### 6. Aggressive Detection (Catch Everything)

```python
OCRConfig.DET_BOX_THRESH = 0.5     # Lower confidence OK
OCRConfig.DET_THRESH = 0.2         # Very sensitive
OCRConfig.DET_MIN_SIZE = 2         # Allow small detections
OCRConfig.DET_MAX_CANDIDATES = 2000
```

**Why?** Lower thresholds catch more text at the cost of potential false positives.

---

## Helper Methods

### Get Configuration as Dictionary

```python
from config_params import OCRConfig

# Get all detection parameters
det_params = OCRConfig.get_detection_params()
# Returns: {'thresh': 0.3, 'box_thresh': 0.7, ...}

# Get preprocessing parameters
preproc_params = OCRConfig.get_detection_preprocessing_params()
# Returns: {'limit_side_len': 960, 'limit_type': 'max', ...}

# Use with postprocessing
from postprocessing import DBPostProcess
postprocess = DBPostProcess(**det_params)
```

### Print Current Configuration

```python
from config_params import OCRConfig

OCRConfig.print_config()
# Prints all parameters with their current values
```

---

## Parameter Tuning Guide

### Sensitivity vs. Selectivity

| Goal                                       | Adjust These Parameters                                   |
| ------------------------------------------ | --------------------------------------------------------- |
| **More sensitive** (catch more text)       | ↓ `DET_THRESH` (0.2-0.25), ↓ `DET_BOX_THRESH` (0.5-0.6)   |
| **More selective** (fewer false positives) | ↑ `DET_THRESH` (0.35-0.4), ↑ `DET_BOX_THRESH` (0.75-0.85) |

### Speed vs. Accuracy

| Goal                  | Adjust These Parameters                                                                                      |
| --------------------- | ------------------------------------------------------------------------------------------------------------ |
| **Faster processing** | ↓ `DET_LIMIT_SIDE_LEN` (640), ↓ `DET_MAX_CANDIDATES` (500), ↑ `REC_BATCH_SIZE` (10), `DET_SCORE_MODE='fast'` |
| **Better accuracy**   | ↑ `DET_LIMIT_SIDE_LEN` (1280), `DET_SCORE_MODE='slow'`, ↓ `REC_BATCH_SIZE` (4)                               |

### Box Size Adjustment

| Goal                            | Adjust These Parameters        |
| ------------------------------- | ------------------------------ |
| **Tighter boxes**               | ↓ `DET_UNCLIP_RATIO` (1.2-1.3) |
| **Bigger boxes** (more context) | ↑ `DET_UNCLIP_RATIO` (2.0-2.5) |
| **Filter small boxes**          | ↑ `DET_MIN_SIZE` (5-10)        |
| **Allow small boxes**           | ↓ `DET_MIN_SIZE` (1-2)         |

---

## Examples

See `example_config_usage.py` for comprehensive examples including:

- Using default configuration
- Using preset configurations
- Custom configuration
- Scenario-based configurations
- Helper methods
- Configuration comparison

Run the example:

```bash
python example_config_usage.py
```

---

## Disabling Configuration

To disable configuration and use only built-in defaults:

1. **Don't import `config_params`** in your code
2. **Or comment out the import**:
   ```python
   # from config_params import OCRConfig  # Disabled
   ```
3. **Or rename/remove `config_params.py`**

The system will automatically fall back to built-in default values.

---

## Migration Guide

### Existing Code

Your existing code continues to work **without any changes**:

```python
# This still works exactly as before
from ocr import SimplePaddleOCR

ocr = SimplePaddleOCR(
    det_model_path="models/en_PP-OCRv3_det_infer.pth",
    rec_model_path="models/en_PP-OCRv5_rec_infer.pth",
    char_dict_path="dicts/en_dict.txt",
    config_path="config.yaml"
)
```

### To Use Configuration

Simply import and customize:

```python
from config_params import OCRConfig
from ocr import SimplePaddleOCR

# Customize
OCRConfig.DET_BOX_THRESH = 0.8

# Use
ocr = SimplePaddleOCR(...)
```

No other changes needed!

---

## Architecture

The configuration system is implemented as an **optional layer** that sits between your code and the OCR modules:

```
Your Code
    ↓
config_params.py (optional)
    ↓
OCR Modules (ocr.py, postprocessing/, preprocessing/)
    ↓
Default Values (built-in)
```

**If `config_params` is available**: Uses configured values  
**If `config_params` is not available**: Uses built-in defaults

This ensures the system works with or without configuration.

---

## Files Modified

- ✅ `config_params.py` - New centralized configuration file
- ✅ `ocr.py` - Updated to support optional configuration
- ✅ `postprocessing/det_postprocess.py` - Updated to support optional configuration
- ✅ `postprocessing/rec_postprocess.py` - Updated to support optional configuration
- ✅ `preprocessing/operators.py` - Updated to support optional configuration
- ✅ `example_config_usage.py` - Comprehensive usage examples
- ✅ `CONFIG_GUIDE.md` - This documentation

---

## FAQ

### Q: Do I need to update my existing code?

**A:** No! Existing code works without changes. Configuration is completely optional.

### Q: What happens if I don't import config_params?

**A:** The system uses built-in default values automatically.

### Q: Can I mix preset configurations with custom values?

**A:** Yes! Load a preset, then override specific parameters:

```python
from config_params import HighQualityConfig
HighQualityConfig.DET_BOX_THRESH = 0.9  # Override one parameter
```

### Q: How do I reset to defaults?

**A:** Simply restart Python or re-import:

```python
from importlib import reload
import config_params
reload(config_params)
```

### Q: Can I create my own presets?

**A:** Yes! Create a class that inherits from `OCRConfig`:

```python
class MyCustomConfig(OCRConfig):
    DET_THRESH = 0.28
    DET_BOX_THRESH = 0.72
    # ... other parameters
```

### Q: Which preset should I use?

**A:**

- **BalancedConfig**: Start here for most cases
- **HighQualityConfig**: Accuracy is critical, speed is less important
- **FastConfig**: Speed is critical, processing many images
- **SmallTextConfig**: Document has very small text
- **NoisyImageConfig**: Low-quality images, scans, or photos

---

## Troubleshooting

### Too Many False Positives

→ Increase `DET_BOX_THRESH` (0.75-0.85)  
→ Increase `DET_THRESH` (0.35-0.4)  
→ Increase `DET_MIN_SIZE` (5-10)

### Missing Text Detections

→ Decrease `DET_THRESH` (0.2-0.25)  
→ Decrease `DET_BOX_THRESH` (0.5-0.6)  
→ Increase `DET_LIMIT_SIDE_LEN` (1280-1600)  
→ Set `DET_LIMIT_TYPE = 'min'`

### Boxes Too Tight / Cutting Off Text

→ Increase `DET_UNCLIP_RATIO` (2.0-2.5)

### Boxes Too Large / Including Background

→ Decrease `DET_UNCLIP_RATIO` (1.2-1.3)

### Slow Processing

→ Decrease `DET_LIMIT_SIDE_LEN` (640-800)  
→ Decrease `DET_MAX_CANDIDATES` (500)  
→ Increase `REC_BATCH_SIZE` (8-10)  
→ Set `DET_SCORE_MODE = 'fast'`

### Poor Recognition Accuracy

→ Check if boxes are capturing full text (adjust `DET_UNCLIP_RATIO`)  
→ Ensure sufficient resolution (`DET_LIMIT_SIDE_LEN >= 960`)  
→ Verify correct dictionary is being used

---

## Best Practices

1. **Start with defaults or a preset** - Don't over-optimize initially
2. **Test incrementally** - Change one parameter at a time
3. **Use print_config()** - Verify current configuration
4. **Document your changes** - Note why you changed parameters
5. **Create scenario functions** - Reusable configurations for different use cases
6. **Monitor performance** - Track accuracy vs. speed trade-offs

---

## Support

For issues, questions, or contributions related to the configuration system, please refer to the main project documentation or create an issue in the repository.

---

**Happy OCR'ing! 🚀**
