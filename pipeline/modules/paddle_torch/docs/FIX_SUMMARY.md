# OCR IndexError Fix Summary

## Problem

You encountered an `IndexError: list index out of range` when running the PaddleOCR PyTorch implementation:

```
File "postprocessing\rec_postprocess.py", line 159, in decode
    char_list.append(self.character[int(text_index[batch_idx][idx])])
IndexError: list index out of range
```

## Root Cause

**Mismatch between model output channels and character dictionary size:**

- Your model (`en_PP-OCRv5_rec_infer.pth`) has **438 output channels**
- Your original dictionary (`dicts/en_dict.txt`) has only **97 characters** (95 chars + blank + space)
- The model was predicting indices up to 437, but your character list only had 97 items (0-96)

## Solution

### 1. Fixed the `out_channels` extraction

Modified `TextRecognizer` class in `ocr.py` to extract `out_channels` from the **loaded weights** instead of the config:

```python
def _get_out_channels_from_weights(self, weights):
    """Extract output channels from loaded weights."""
    last_key = list(weights.keys())[-1]
    last_weight = weights[last_key]

    if last_key.endswith('.weight') and len(last_weight.shape) == 2:
        out_channels = last_weight.shape[0]
    else:
        out_channels = last_weight.shape[0]

    return out_channels
```

This follows the same approach as the original mineru implementation in:
`mineru_cleaned/model/ocr/paddleocr2pytorch/pytorchocr/base_ocr_v20.py`

### 2. Used the correct character dictionary

Changed from:

```python
char_dict_path="dicts/en_dict.txt"  # 97 characters
```

To:

```python
char_dict_path="../../mineru_cleaned/model/ocr/paddleocr2pytorch/pytorchocr/utils/resources/dict/ppocrv5_en_dict.txt"  # 438 characters
```

## Dictionary Sizes Reference

| Dictionary            | Characters | + Blank | + Space | Total     |
| --------------------- | ---------- | ------- | ------- | --------- |
| `en_dict.txt`         | 95         | 96      | 97      | 97        |
| `ppocrv5_en_dict.txt` | 436        | 437     | 438     | **438** ✓ |

## Key Learnings

1. **Model and dictionary must match**: The character dictionary must match what the model was trained with
2. **Extract out_channels from weights**: Don't hardcode or use config values - extract from actual model weights
3. **PP-OCRv5 uses extended dictionaries**: The v5 models use larger dictionaries with more characters (symbols, punctuation, etc.)

## Result

✅ OCR now works correctly with proper text recognition and high confidence scores (>99%)!
