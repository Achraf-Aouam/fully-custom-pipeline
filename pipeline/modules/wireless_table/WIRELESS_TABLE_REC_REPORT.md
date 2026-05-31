# Wireless Table Reconstruction - Complete Implementation Report

## Executive Summary

The **Wireless Table Reconstruction (WTR)** system is a sophisticated deep learning pipeline designed to reconstruct tabular structures from images of "lineless" or "wireless" tables (tables without visible grid lines). The system combines computer vision models with OCR (Optical Character Recognition) to extract both table cell boundaries and their textual content.

---

## 1. System Overview

### Purpose

To extract structured table data from scanned documents or images that contain tables without visible borders or grid lines. The output is:

- **HTML table representation**
- **Cell bounding boxes** (physical coordinates)
- **Logical cell coordinates** (row/column indices)

### Key Architecture Components

```
Input Image
    ↓
[Preprocessing + Resizing]
    ↓
[LORE Detect Model] → Detects table cell boundaries (4-point polygons)
    ↓
[LORE Process Model] → Determines logical row/column positions
    ↓
[OCR Integration] → Matches text to cells
    ↓
[Post-processing] → Resolves overlaps, generates HTML
    ↓
Output: HTML + Cell Coordinates + Logical Grid
```

---

## 2. Model Pipeline Architecture

### 2.1 Overall Flow

The system uses a **two-stage LORE (Layout Recognition Engine)** approach:

```python
LinelessTableRecognition()
    ├── Stage 1: Detection (LORE Detect)
    │   ├── Input: Preprocessed image (768x768)
    │   ├── Output: Heatmap + dimension predictions + anchor offsets + cell references
    │   └── Purpose: Detect table cell boundaries as 4-point polygons
    │
    ├── Stage 2: Cell Position Recognition (LORE Process)
    │   ├── Input: Cell features + cell coordinates
    │   ├── Output: Logical grid coordinates (row_start, row_end, col_start, col_end)
    │   └── Purpose: Determine cell positions in the table grid
    │
    ├── OCR Matching
    │   ├── Input: OCR results + detected cell polygons
    │   ├── Output: Text associated with each cell
    │   └── Purpose: Link OCR text to table cells
    │
    └── Post-processing & Output Generation
        ├── Deduplication of overlapping cells
        ├── Row/column conflict resolution
        ├── Sorting and text grouping
        └── HTML table generation
```

### 2.2 Model Details

#### **Model Type: LORE (Layout Recognition Engine)**

**Location:** `TSRLore` class in `table_structure_lore.py`

**Model Architecture:**

- **Detection Head**: `lore_detect.onnx`

  - Backbone: ResNet-based encoder
  - Output heads:
    - `hm`: Heatmap (confidence for cell presence)
    - `st`: Start point coordinates
    - `wh`: Width/Height predictions
    - `ax`: Axis offsets
    - `cr`: Cell reference features
    - `reg`: Regression adjustments

- **Processing Head**: `lore_process.onnx`
  - Takes detected cell features
  - Outputs logical grid coordinates (row/col indices)
  - Maps physical bounding boxes to logical table structure

**Input Specification:**

- Size: 768×768 pixels (fixed)
- Format: RGB image normalized with mean=[0.408, 0.447, 0.470], std=[0.289, 0.274, 0.278]
- Batch size: 1

**Model Files:**

- Source: ModelScope RapidAI/RapidTable repository
- `lore_detect`: Detects physical cell boundaries
- `lore_process`: Maps cells to logical grid positions

---

## 3. Detailed Pipeline Processing Steps

### 3.1 Input Processing

**Class:** `LinelessTableRecognition`  
**Method:** `__call__()`

#### Input Parameters:

```python
content: Union[str, np.ndarray, bytes, Path, Image.Image]  # Image input
ocr_result: Optional[List] = None  # Pre-computed OCR results
need_ocr: bool = True  # Whether to include OCR text matching
```

#### Step 1: Image Loading

```python
img = self.load_img(content)  # Converts any format to np.ndarray (H×W×3)
```

---

### 3.2 Stage 1: Preprocessing

**Method:** `TSRLore.preprocess()`

**Purpose:** Normalize image to fixed 768×768 input size

**Process:**

```
Input Image (arbitrary size: H×W)
    ↓
1. Calculate affine transformation
   - Center: [0, 0]
   - Scale: max(H, W)
   - Maps to 768×768 output space

2. Apply affine warp to resize and normalize

3. Normalize values
   - Scale to [0, 1]: image / 255
   - Apply mean subtraction: (image - mean)
   - Apply standard deviation: / std

4. Convert to CHW format
   - Transpose: (H,W,3) → (3,H,W)
   - Add batch dimension: (3,768,768) → (1,3,768,768)
```

**Output:**

```python
{
    "img": np.ndarray(1, 3, 768, 768),  # Normalized input image
    "meta": {
        "c": np.array([0, 0]),  # Center
        "s": max(H, W),  # Scale
        "out_height": 192,  # 768 // 4 (feature map size)
        "out_width": 192    # 768 // 4
    }
}
```

---

### 3.3 Stage 2: Detection Model Inference

**Method:** `TSRLore.infer()`

**Model Input:**

- Normalized 768×768 image

**Model Output (from ONNX session):**

```python
hm:  np.ndarray  # Heatmap of cell centers (1, 1, 192, 192)
st:  np.ndarray  # Start point predictions
wh:  np.ndarray  # Width/height predictions for 4 corners
ax:  np.ndarray  # Axis adjustment values
cr:  np.ndarray  # Cell reference features
reg: np.ndarray  # Regression refinements
```

**Processing Steps:**

#### Step 2a: Heatmap Processing

```python
hm = sigmoid(hm)  # Convert to probabilities [0, 1]
hm, keep = _nms(hm)  # Apply Non-Maximum Suppression
                      # Suppresses weak local maxima, keeps only peaks
```

#### Step 2b: Peak Detection

```python
scores, inds, clses, ys, xs = _topk(hm, K=3000)
# Extract top-K (3000) cell center candidates by confidence score
# Returns: confidence scores and positions (y, x)
```

#### Step 2c: Coordinate Refinement

```python
# Apply regression corrections to center positions
xs = xs + reg[:, :, 0]  # X offset
ys = ys + reg[:, :, 1]  # Y offset

# Extract width/height predictions and convert to 4 corner points
wh = _tranpose_and_gather_feat(wh, inds)
# Creates 4-point polygon: [p1, p2, p3, p4] where each point is (x, y)
```

#### Step 2d: Create Cell Bounding Boxes

```
For each detected center (xs, ys):
    ├─ Extract width/height for 4 points: wh[..., 0:8] (8 values: x1,y1,x2,y2,x3,y3,x4,y4)
    ├─ Compute 4 corner coordinates as offsets from center:
    │  p1 = (xs - wh[0], ys - wh[1])
    │  p2 = (xs - wh[2], ys - wh[3])
    │  p3 = (xs - wh[4], ys - wh[5])
    │  p4 = (xs - wh[6], ys - wh[7])
    │
    └─ Result: Quadrilateral polygon representing cell boundary
```

#### Step 2e: Cell-Point Matching

```python
cc_match = compute_point_to_cell_assignment()
# Matches each of 4 corner points to cell features (for feature extraction)

cr_feat = _get_4ps_feat(cc_match, cr)
# Extracts features from cell reference map for each corner
# Aggregates features into single cell representation
```

#### Step 2f: Coordinate Transform Back to Image Space

```python
# Inverse affine transformation
# Maps from 768×768 feature space back to original image size
dets = ctdet_4ps_post_process_upper_left(
    dets,
    center=[0,0],
    scale=max(H,W),
    output_height=192,
    output_width=192
)
# Result: 4-point polygons in original image coordinates
```

**Output of Detection Stage:**

```python
slct_output_dets: np.ndarray  # Shape: (N, 4, 2)
                              # N detected cells, each with 4 corner points (x,y)

slct_logi_feat: np.ndarray    # Shape: (1, N, 4)
                              # Raw logical grid predictions (to be processed)

slct_dets_feat: np.ndarray    # Shape: (1, N, 8)
                              # 8D feature vector for each cell
```

---

### 3.4 Stage 3: Logical Cell Position Prediction

**Method:** `TSRLore.infer()` (second part)

**Purpose:** Map physical cell bounding boxes to logical table structure

**Process:**

```python
# Input: Cell boundary features + cell position predictions
slct_logi_feat   # Cell feature embedding
slct_dets_feat   # 8D feature vector per cell

# Pass through LORE Process model
_, slct_logi = self.process_session([slct_logi_feat, slct_dets_feat])

# Output: slct_logi has shape (1, N, 4) where each cell gets:
# [row_start, row_end, col_start, col_end]
```

**Post-processing of Logical Coordinates:**

```python
def postprocess(slct_logi):
    for logic_points in slct_logi[0]:
        # Fix coordinates that are too close (would result in 0-width/height)
        if abs(logic_points[0] - logic_points[1]) < 0.2:
            row = (logic_points[0] + logic_points[1]) / 2
            logic_points[0] = row
            logic_points[1] = row

        if abs(logic_points[2] - logic_points[3]) < 0.2:
            col = (logic_points[2] + logic_points[3]) / 2
            logic_points[2] = col
            logic_points[3] = col

    # Convert float predictions to integers (grid indices)
    logi_floor = np.floor(slct_logi)
    dev = slct_logi - logi_floor
    slct_logi = np.where(dev > 0.5, logi_floor + 1, logi_floor)

    return slct_logi.astype(int)  # [row_start, row_end, col_start, col_end]
```

**Output:**

```python
logi_points: np.ndarray  # Shape: (N, 4)
                         # Each row: [row_start, row_end, col_start, col_end]
```

---

### 3.5 OCR Integration & Text Matching

**Method:** `LinelessTableRecognition.__call__()` (main pipeline)

**Purpose:** Associate recognized text with table cells

#### Step 1: OCR-Cell Matching

```python
cell_box_det_map, no_match_ocr_det = match_ocr_cell(
    ocr_result,    # List of OCR detections: [[points], text, confidence]
    polygons       # N detected cell polygons (4-point format)
)

# Result: Dictionary mapping cell_id → [ocr_detections in that cell]
```

#### Step 2: Fill Empty Cells

```python
# If a cell has no OCR match, use the cell boundary itself as placeholder
cell_box_det_map = self.fill_blank_rec(img, polygons, cell_box_det_map)
```

#### Step 3: Create Unified Data Structure

```python
t_rec_ocr_list = self.transform_res(cell_box_det_map, polygons, logi_points)

# Each entry contains:
{
    "t_box": [xmin, ymin, xmax, ymax],  # Physical bounding box
    "t_logic_box": [r_start, r_end, c_start, c_end],  # Logical position
    "t_ocr_res": [
        [[xmin, ymin, xmax, ymax], "text"],  # OCR detections in cell
        ...
    ]
}
```

---

### 3.6 Post-Processing: Deduplication & Conflict Resolution

#### Step 1: Filter Overlapping/Duplicated Boxes

```python
deleted_idx_set = filter_duplicated_box([box for box in t_rec_ocr_list])

# Removes cells with:
# - IOU > 0.8 (high overlap)
# - One cell completely contains another
```

#### Step 2: Handle Row/Column Overlaps

```python
t_rec_ocr_list, grid = self.handle_overlap_row_col(t_rec_ocr_list)

# Creates 2D grid: grid[row][col]
# For cells spanning multiple rows/cols:
#   - If same cell occupies same grid position: merge OCR results
#   - Keeps union of all text in multi-span cells
#
# Removes duplicate entries where multiple detected cells map to same grid position
```

**Grid Structure Example:**

```
Table with 3 rows, 3 columns:

    [Cell0] [Cell1] [Cell2]
    [Cell3] [Cell4] [Cell5]
    [Cell6] [Cell7] [Cell8]

grid = [
    [Cell0, Cell1, Cell2],
    [Cell3, Cell4, Cell5],
    [Cell6, Cell7, Cell8]
]

# Multi-span cell example:
# If Cell0 spans rows 0-1, cols 0-1:
grid = [
    [Cell0, Cell0, Cell2],
    [Cell0, Cell0, Cell5],
    [Cell6, Cell7, Cell8]
]
```

#### Step 3: Sort and Group OCR Results by Row

```python
t_rec_ocr_list = self.sort_and_gather_ocr_res(t_rec_ocr_list)

# For each cell:
#   1. Sort OCR detections left-to-right (by x-coordinate)
#   2. Group text by row (vertically aligned text lines)
#   3. Concatenate same-row text with spaces
```

---

### 3.7 HTML Table Generation

**Function:** `plot_html_table(logi_points, cell_box_det_map)`

**Purpose:** Convert structured data to HTML table format

**Process:**

```python
# Create HTML table structure
# For each cell position in grid:
#   <tr><td>cell_text</td></tr>
#
# Parameters:
# - logi_points: List of [r_start, r_end, c_start, c_end] for each cell
# - cell_box_det_map: Dict mapping cell_id → OCR text results
#
# Output: HTML string representing the table
```

**Output HTML Example:**

```html
<table>
  <tr>
    <td>Header1</td>
    <td>Header2</td>
  </tr>
  <tr>
    <td>Data1</td>
    <td>Data2</td>
  </tr>
</table>
```

---

### 3.8 Output Sorting & Visualization

```python
_, idx_list = sorted_ocr_boxes(
    [t_box_ocr["t_box"] for t_box_ocr in t_rec_ocr_list]
)

# Sorts cells in reading order (top-to-bottom, left-to-right)
# Returns indices to reorder cells

# Apply sorting to all outputs
polygons = np.array(polygons).reshape(-1, 8)  # (N, 8) format
logi_points = np.array(logi_points)            # (N, 4) format
```

---

## 4. Key Data Structures

### 4.1 Input: OCR Result Format

```python
ocr_result = [
    [
        [[x1, y1], [x2, y2], [x3, y3], [x4, y4]],  # 4-point polygon
        "detected_text",
        confidence_score
    ],
    ...
]
```

### 4.2 Detection Output Format

```python
polygons: np.ndarray  # Shape: (N, 8)
# Each row: [x1, y1, x2, y2, x3, y3, x4, y4] (4-point polygon flattened)

logi_points: np.ndarray  # Shape: (N, 4)
# Each row: [row_start, row_end, col_start, col_end]

cell_bboxes: np.ndarray  # Shape: (N, 4)
# Each row: [xmin, ymin, xmax, ymax] (axis-aligned bounding box)
```

### 4.3 Output: LinelessTableOutput

```python
@dataclass
class LinelessTableOutput:
    pred_html: str              # HTML table representation
    cell_bboxes: np.ndarray     # (N, 8) - 4-point polygons
    logic_points: np.ndarray    # (N, 4) - logical grid positions
    elapse: float               # Processing time in seconds
```

---

## 5. Key Algorithms & Utilities

### 5.1 Non-Maximum Suppression (NMS)

**Function:** `_nms(heat, kernel=3)`

```python
# Suppresses non-peak responses in heatmap
# Keeps only local maxima using max pooling
hmax = max_pool(heat, kernel=3)
keep = hmax == heat  # Only peaks survive comparison
```

### 5.2 Top-K Selection

**Function:** `_topk(scores, K=3000)`

```python
# Efficiently selects top K candidates by score
# Returns: top_scores, top_indices, classes, y_coords, x_coords
# Uses partial sort (argpartition) for efficiency
```

### 5.3 Feature Gathering

**Function:** `_tranpose_and_gather_feat(feat, ind)`

```python
# Gathers features along dimensions based on indices
# Used to extract model predictions for selected locations
# Transpose → reshape → gather → return
```

### 5.4 Affine Transformation

**Function:** `get_affine_transform_upper_left(center, scale, output_size)`

```python
# Computes 2×3 affine transformation matrix
# Maps between original image space and 768×768 model input space
# Parameters:
#   - center: Image center coordinates
#   - scale: Image scale (max dimension)
#   - output_size: Target size (768, 768)
#   - inv: Whether to compute inverse transform
```

### 5.5 Box Overlap Detection

**Function:** `filter_duplicated_box(table_boxes)`

```python
# Identifies and removes duplicate/overlapping detections
# Uses IOU (Intersection-over-Union) > 0.8 as overlap threshold
# Also checks containment: if one box contains another, removes contained box
# Returns: Set of indices to delete
```

### 5.6 OCR Sorting

**Function:** `sorted_ocr_boxes(boxes, threshold=0.3)`

```python
# Sorts boxes in natural reading order (top-to-bottom, left-to-right)
# Groups boxes at similar y-coordinates (within threshold=0.3) as same row
# Returns: sorted_boxes, indices_for_reordering
```

### 5.7 Box Format Conversions

```python
# Conversion between formats:

# 4-point format → 4-element format
box_4_2_poly_to_box_4_1([p1, p2, p3, p4])  → [xmin, ymin, xmax, ymax]

# 4-element format → 4-point format
box_4_1_poly_to_box_4_2([xmin, ymin, xmax, ymax])  → [p1, p2, p3, p4]
```

---

## 6. Model Task Summary

### LORE Detection Model Tasks:

1. **Cell Center Detection**

   - Predict confidence scores for cell center locations
   - Output: Heatmap of cell probability

2. **Cell Boundary Prediction**

   - For each detected center, predict offset to 4 corner points
   - Output: 8 coordinate values (x, y for each of 4 corners)

3. **Feature Extraction**

   - Extract features from detected cells
   - Used by process model for logical position inference

4. **Confidence Scoring**
   - Provide confidence score for each detection
   - Used to filter low-confidence detections (threshold: 0.15)

### LORE Process Model Tasks:

1. **Logical Grid Position Assignment**

   - Takes detected cell and its features
   - Outputs logical row and column indices
   - Converts pixel-space cells to grid-space indices

2. **Row Span Determination**

   - Predicts row_start and row_end (for multi-row cells)

3. **Column Span Determination**
   - Predicts col_start and col_end (for multi-column cells)

---

## 7. Processing Pipeline Summary

```
┌─────────────────────────────────────┐
│  Input Image + OCR Results          │
└────────────────┬────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────┐
│  Preprocess & Normalize             │
│  • Affine transform to 768×768      │
│  • Normalize with mean/std          │
│  • Convert to NCHW format           │
└────────────────┬────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────┐
│  LORE Detection Model               │
│  • Heatmap generation               │
│  • Non-maximum suppression          │
│  • Peak detection (top-K)           │
│  • 4-point polygon creation         │
│  • Coordinate refinement            │
│  • Back-projection to image space   │
└────────────────┬────────────────────┘
                 │
        ┌────────┴────────┐
        │                 │
        ▼                 ▼
    Polygons          Raw Features
    (4-point)         for Process

                 │
                 ▼
┌─────────────────────────────────────┐
│  LORE Process Model                 │
│  • Cell → Grid mapping              │
│  • Output logical coordinates       │
│  [row_start, row_end,               │
│   col_start, col_end]               │
└────────────────┬────────────────────┘
                 │
    ┌────────────┴────────────┐
    │                         │
    ▼                         ▼
Polygons                  Logical Points

                 │
                 ▼
┌─────────────────────────────────────┐
│  OCR Integration                    │
│  • Match OCR text to cells          │
│  • Fill empty cells                 │
│  • Create unified structure         │
└────────────────┬────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────┐
│  Post-processing                    │
│  1. Remove duplicates (IOU > 0.8)   │
│  2. Resolve row/col overlaps        │
│  3. Sort OCR results by position    │
│  4. Group text by row               │
└────────────────┬────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────┐
│  HTML Generation & Sorting          │
│  • Create HTML table structure      │
│  • Sort cells in reading order      │
│  • Final output packaging           │
└────────────────┬────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────┐
│  Output                             │
│  • pred_html: HTML table            │
│  • cell_bboxes: (N, 8) polygons     │
│  • logic_points: (N, 4) grid pos    │
│  • elapse: processing time          │
└─────────────────────────────────────┘
```

---

## 8. Configuration & Models

### Model Sources

```
Root URL: https://www.modelscope.cn/models/RapidAI/RapidTable/resolve/master/

Models:
- lore_detect: /lore/detect.onnx (Cell boundary detection)
- lore_process: /lore/process.onnx (Logical position assignment)
```

### Inference Configuration

```python
@dataclass
class LinelessTableInput:
    model_type: str = "lore"           # Model architecture
    model_path: Dict[str, str] = None  # Paths to .onnx files
    use_cuda: bool = False             # Enable CUDA acceleration
    device: str = "cpu"                # Device: "cpu" or "cuda"
```

### ONNX Runtime Settings

- **Graph Optimization:** All optimizations enabled
- **Execution Providers (priority):**
  1. CUDA (if available)
  2. DirectML (Windows)
  3. CPU (fallback)
- **Memory Management:** CPU memory arena enabled

---

## 9. Performance Considerations

### Model Inference Specs

- **Input Size:** 768×768 fixed
- **Batch Size:** 1 (single image processing)
- **Top-K Detections:** 3000 cells maximum
- **Confidence Threshold:** 0.15 (filters low confidence detections)
- **IOU Threshold:** 0.8 (duplicate removal)

### Bottlenecks & Optimizations

1. **Affine Transformation:** Uses OpenCV (GPU-accelerated if available)
2. **NMS:** Custom NumPy implementation (could be optimized)
3. **ONNX Inference:** Hardware acceleration via CUDA/DirectML
4. **Post-processing:** Mostly NumPy operations

---

## 10. Error Handling

The pipeline includes try-catch blocks to:

- Log exceptions during inference
- Return empty/null outputs on failure
- Prevent pipeline crashes from stopping the process
- Continue processing next images

```python
try:
    polygons, logi_points = self.table_structure(img)
    # ... processing steps ...
except Exception:
    logging.warning(traceback.format_exc())
    return LinelessTableOutput("", None, None, 0.0)
```

---

## 11. Key Configuration Parameters

| Parameter            | Value                 | Purpose                   |
| -------------------- | --------------------- | ------------------------- |
| Input Size           | 768×768               | Fixed model input         |
| Mean                 | [0.408, 0.447, 0.470] | Image normalization       |
| Std                  | [0.289, 0.274, 0.278] | Image normalization       |
| Max Detections (K)   | 3000                  | Top-K cell candidates     |
| Confidence Threshold | 0.15                  | Cell detection filter     |
| IOU Threshold        | 0.8                   | Duplicate removal         |
| OCR Row Threshold    | 0.3                   | Same-row text grouping    |
| Min Row/Col Width    | 0.2                   | Coordinate validity check |

---

## 12. Dependencies

### External Libraries

- **ONNX Runtime:** Model inference
- **OpenCV (cv2):** Image processing, affine transforms
- **NumPy:** Array operations, numerical computing
- **Shapely:** Polygon operations for IOU calculation
- **PIL/Pillow:** Image format conversions

### Internal Modules

- `table_structure_lore.py`: LORE model wrapper
- `utils_table_lore_rec.py`: Detection post-processing
- `utils_table_recover.py`: OCR matching and cell consolidation
- `utils.py`: Image loading, model management

---

## 13. Example Usage

```python
from lineless_table_rec import LinelessTableRecognition, LinelessTableInput

# Initialize model
config = LinelessTableInput(
    model_type="lore",
    model_path=None,  # Auto-download
    use_cuda=True
)
recognizer = LinelessTableRecognition(config)

# Process image with OCR results
output = recognizer(
    content="path/to/image.jpg",
    ocr_result=[...],  # OCR detections
    need_ocr=True
)

# Results
print(output.pred_html)       # HTML table
print(output.cell_bboxes)     # Cell coordinates (N, 8)
print(output.logic_points)    # Grid positions (N, 4)
print(output.elapse)          # Processing time
```

---

## 14. Summary

The Wireless Table Reconstruction system is a comprehensive deep learning pipeline that:

1. **Detects** table cell boundaries using a CenterNet-based architecture
2. **Assigns** logical grid positions to detected cells
3. **Integrates** OCR text with table cells
4. **Resolves** overlaps and conflicts
5. **Generates** structured HTML output

The system handles complex cases including:

- Multi-row/multi-column cells
- Overlapping detection boxes
- Missing OCR results
- Non-rectangular cell boundaries

The two-stage LORE model (detect + process) provides both physical cell coordinates and logical grid positions, enabling robust table reconstruction from lineless document images.

---

_Report Generated: October 21, 2025_
