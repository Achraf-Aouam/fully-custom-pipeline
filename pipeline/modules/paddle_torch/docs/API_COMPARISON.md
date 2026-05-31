# OCR API Comparison: paddle_torch vs mineru_cleaned

## Overview

This document compares the client-facing APIs of your custom `paddle_torch` implementation with the original `mineru_cleaned` OCR implementation to determine seamless compatibility.

---

## Main Class Initialization

### mineru_cleaned (PytorchPaddleOCR)

```python
from mineru_cleaned.model.ocr.paddleocr2pytorch.pytorch_paddle import PytorchPaddleOCR

ocr = PytorchPaddleOCR(
    lang="ch",                      # Language selection
    enable_merge_det_boxes=True,    # Box merging
    det_db_box_thresh=0.5,          # Detection threshold
    det_db_unclip_ratio=1.6,        # Unclip ratio
    # ... other kwargs
)
```

### paddle_torch (SimplePaddleOCR)

```python
from paddle_torch.ocr import SimplePaddleOCR

ocr = SimplePaddleOCR(
    det_model_path="path/to/det.pth",       # Required: explicit path
    rec_model_path="path/to/rec.pth",       # Required: explicit path
    char_dict_path="path/to/dict.txt",      # Required: explicit path
    config_path="config.yaml",              # Required: config file
    device="cuda"                            # Device selection
)
```

**🔴 INCOMPATIBILITY**:

- mineru uses auto-download with language selection
- paddle_torch requires explicit model paths
- Different initialization parameters

---

## Main OCR Method

### mineru_cleaned

```python
# Returns: List[List[List[box, (text, score)]]] or List[None]
results = ocr.ocr(
    img,                                # np.ndarray, list, str, or bytes
    det=True,                          # Enable detection
    rec=True,                          # Enable recognition
    mfd_res=None,                      # Math formula detection results
    tqdm_enable=False,                 # Progress bar
    tqdm_desc="OCR-rec Predict"        # Progress description
)

# Example return format:
# [
#     [
#         [[x1,y1,x2,y2,x3,y3,x4,y4], ("text", 0.95)],
#         [[x1,y1,x2,y2,x3,y3,x4,y4], ("text2", 0.92)]
#     ]
# ]
```

### paddle_torch

```python
# Returns: List[Tuple[box, (text, score)]]
results = ocr.ocr(
    img,              # np.ndarray or str (path)
    det=True,         # Enable detection
    rec=True          # Enable recognition
)

# Example return format:
# [
#     ([[x1,y1], [x2,y2], [x3,y3], [x4,y4]], ("text", 0.95)),
#     ([[x1,y1], [x2,y2], [x3,y3], [x4,y4]], ("text2", 0.92))
# ]
```

**🟡 PARTIAL COMPATIBILITY**:

- ✅ Both accept `img`, `det`, `rec` parameters
- ✅ Both return box + text + confidence
- 🔴 Different return structures:
  - mineru: Nested list `[[box, (text, score)]]`
  - paddle_torch: Flat list `[(box, (text, score))]`
- 🔴 mineru wraps in outer list, paddle_torch doesn't
- 🔴 mineru supports additional params: `mfd_res`, `tqdm_enable`, `tqdm_desc`
- 🔴 mineru handles list of images when det=True (with error), paddle_torch doesn't

---

## Usage in RapidTable

### How RapidTable Uses OCR

```python
# From RapidTable.py line 89
raw_ocr_result = self.ocr_engine.ocr(bgr_image)[0]  # Takes first element!

# Then processes result:
for item in raw_ocr_result:
    if len(item) == 3:
        boxes.append(item[0])
        texts.append(escape_html(item[1]))
        scores.append(item[2])
    elif len(item) == 2 and isinstance(item[1], tuple):
        boxes.append(item[0])
        texts.append(escape_html(item[1][0]))
        scores.append(item[1][1])
```

**Key Observation**: RapidTable expects `ocr_result[0]` to be a list of items where each item is:

- Format 1: `[box, text, score]` (3 elements)
- Format 2: `[box, (text, score)]` (2 elements with tuple)

---

## Box Format Differences

### mineru_cleaned

- Returns boxes as numpy arrays
- Flattened format: `[x1,y1,x2,y2,x3,y3,x4,y4]` (8 values)

### paddle_torch

- Returns boxes as lists via `.tolist()`
- Point format: `[[x1,y1], [x2,y2], [x3,y3], [x4,y4]]` (4 points)

**🔴 INCOMPATIBILITY**: Different box coordinate formats

---

## Direct Call Method

### mineru_cleaned (TextSystem)

```python
# __call__ returns: (dt_boxes, rec_res)
dt_boxes, rec_res = ocr(img, mfd_res=None)

# Where:
# - dt_boxes: List of numpy arrays (filtered by drop_score)
# - rec_res: List of (text, score) tuples
```

### paddle_torch

```python
# No direct __call__ on SimplePaddleOCR
# But has __call__ on TextDetector and TextRecognizer individually
```

**🔴 INCOMPATIBILITY**: paddle_torch doesn't support direct call on main class

---

## Summary of Compatibility Issues

### ❌ Major Incompatibilities:

1. **Initialization API**: Completely different parameters
2. **Return Format**: Different nesting structure (mineru wraps in list)
3. **Box Format**: Flattened vs nested points
4. **Missing Methods**: paddle_torch lacks `__call__` on main class
5. **Missing Parameters**: No `mfd_res`, `tqdm_enable`, `tqdm_desc` support

### ✅ What Works:

1. Method name `ocr()` is the same
2. Core parameters `det`, `rec` exist in both
3. Both return box + text + confidence (just formatted differently)

---

## Can You Switch Seamlessly?

### Answer: **NO, not without modifications** ❌

The APIs are **similar in concept but incompatible in detail**. RapidTable specifically expects:

1. `ocr.ocr(img)[0]` to work (expects outer list wrapper)
2. Each item to be `[box, (text, score)]` format
3. Boxes in a specific format that RapidTable processes

---

## Recommended Approach to Make Compatible

### Option 1: Create Adapter Wrapper

Create a wrapper class that makes paddle_torch API-compatible:

```python
class PaddleTorchAdapter:
    def __init__(self, paddle_torch_ocr):
        self.ocr_engine = paddle_torch_ocr

    def ocr(self, img, det=True, rec=True, **kwargs):
        # Call your implementation
        results = self.ocr_engine.ocr(img, det=det, rec=rec)

        # Wrap in outer list to match mineru format
        if results:
            return [results]
        return [None]

    def __call__(self, img, **kwargs):
        # Forward to ocr method
        return self.ocr(img, **kwargs)
```

### Option 2: Modify paddle_torch.ocr.SimplePaddleOCR

Add compatibility layer directly in your implementation:

```python
def ocr(self, img, det=True, rec=True, mfd_res=None, tqdm_enable=False, tqdm_desc=""):
    # ... existing code ...

    # Wrap results in outer list for compatibility
    if results:
        return [results]  # Match mineru format
    return [None]
```

### Option 3: Modify RapidTable

Update RapidTable to handle both formats (not recommended - violates your goal of minimal changes).

---

## Recommendation

**Use Option 1 (Adapter Wrapper)** because:

- ✅ Minimal changes to table processing code
- ✅ Keeps your paddle_torch implementation clean
- ✅ Easy to test both implementations
- ✅ Clear separation of concerns
- ✅ Can add missing parameters (mfd_res, tqdm) as pass-through

Example implementation:

```python
class PaddleTorchCompatAdapter:
    """Adapter to make paddle_torch compatible with mineru OCR API."""

    def __init__(self, det_model_path, rec_model_path, char_dict_path,
                 config_path="config.yaml", device="cuda", **kwargs):
        from paddle_torch.ocr import SimplePaddleOCR
        self.ocr_engine = SimplePaddleOCR(
            det_model_path=det_model_path,
            rec_model_path=rec_model_path,
            char_dict_path=char_dict_path,
            config_path=config_path,
            device=device
        )
        # Store any additional kwargs for compatibility
        self.drop_score = kwargs.get('drop_score', 0.5)

    def ocr(self, img, det=True, rec=True, mfd_res=None,
            tqdm_enable=False, tqdm_desc="OCR-rec Predict"):
        """OCR method compatible with mineru API."""
        # Note: mfd_res, tqdm params ignored for now
        results = self.ocr_engine.ocr(img, det=det, rec=rec)

        # Filter by drop_score if needed
        if results and isinstance(results, list):
            filtered = [
                (box, (text, score))
                for box, (text, score) in results
                if score >= self.drop_score
            ]
            return [filtered] if filtered else [None]

        return [None]

    def __call__(self, img, mfd_res=None):
        """Direct call compatible with mineru TextSystem."""
        results = self.ocr_engine.ocr(img, det=True, rec=True)

        if not results:
            return None, None

        # Separate boxes and recognition results
        dt_boxes = [box for box, _ in results]
        rec_res = [res for _, res in results]

        return dt_boxes, rec_res
```

Then in RapidTable, simply replace:

```python
# OLD:
from ....model.ocr.paddleocr2pytorch.pytorch_paddle import PytorchPaddleOCR

# NEW:
from paddle_torch_adapter import PaddleTorchCompatAdapter as PytorchPaddleOCR
```
