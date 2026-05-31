# %%

# Import necessary libraries
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import sys

# Add the paddle_torch directory to the path
wip_path = r"d:\CS\CBI\fully_custom_pipeline\WIP"
if wip_path not in sys.path:
    sys.path.insert(0, wip_path)
from paddle_torch.ocr import SimplePaddleOCR
from paddle_torch.config_params import CustomConfig

# %%

# Load the wired_table image
img_path = "./corrected_wired_table.png"
if not os.path.exists(img_path):
    print(f"Image not found at {img_path}")
    # Try alternative paths
    alt_paths = [
        "../../WIP/paddle_torch/wired_table.png",
        "wired_table.png",
        "../wired_table.png",
    ]
    for alt_path in alt_paths:
        if os.path.exists(alt_path):
            img_path = alt_path
            print(f"Found image at {img_path}")
            break
    else:
        print("Could not find wired_table.png in any expected location")

# Load the image
img = cv2.imread(img_path)
if img is not None:
    print(f"Image loaded successfully: {img.shape}")
    # Display the original image
    plt.figure(figsize=(12, 8))
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title("Original Wired Table Image")
    plt.axis("off")
    plt.show()
else:
    print("Failed to load image")

# %%
# Initialize PaddleOCR
try:
    ocr = SimplePaddleOCR(
        det_model_path="../paddle_torch/models/Multilingual_PP-OCRv3_det_infer.pth",
        rec_model_path="../paddle_torch/models/en_PP-OCRv5_rec_infer.pth",
        char_dict_path="../paddle_torch/dicts/ppocrv5_en_dict.txt",
        config_path="../paddle_torch/config.yaml",
        device="cuda",  # Change to "cuda" if you have GPU
        quality_config=CustomConfig,
    )
    print("PaddleOCR initialized successfully!")

    # Run OCR on the image
    print("Running OCR...")
    results = ocr.ocr(img, det=True, rec=True)
    print(f"OCR completed! Found {len(results)} text regions.")

except Exception as e:
    print(f"Error initializing or running OCR: {e}")
    results = []

# %%
# Print and save OCR results
if results:
    print("=" * 60)
    print("OCR RESULTS:")
    print("=" * 60)

    for i, (box, (text, confidence)) in enumerate(results):
        print(f"Region {i+1}:")
        print(f"  Text: '{text}'")
        print(f"  Confidence: {confidence:.4f}")
        print(f"  Bounding Box: {box}")
        print("-" * 40)

    # Save results to a file
    import json

    results_dict = {
        "image_path": img_path,
        "num_regions": len(results),
        "results": [
            {
                "region_id": i + 1,
                "text": text,
                "confidence": float(confidence),
                "bounding_box": box.tolist() if hasattr(box, "tolist") else box,
            }
            for i, (box, (text, confidence)) in enumerate(results)
        ],
    }

    output_path = "ocr_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results_dict, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to: {output_path}")
else:
    print("No OCR results to display.")


# %%
# Visualize OCR results with overlay on image
if results and img is not None:
    # Create a copy of the image for overlay
    img_overlay = img.copy()

    # Colors for different text regions (BGR format for OpenCV)
    colors = [
        (0, 255, 0),  # Green
        (255, 0, 0),  # Blue
        (0, 0, 255),  # Red
        (255, 255, 0),  # Cyan
        (255, 0, 255),  # Magenta
        (0, 255, 255),  # Yellow
    ]

    for i, (box, (text, confidence)) in enumerate(results):
        # Get color for this region
        color = colors[i % len(colors)]

        # Convert box to integer coordinates
        box = np.array(box, dtype=np.int32)

        # Draw bounding box
        cv2.polylines(img_overlay, [box], True, color, 2)

        # Add text label with confidence
        label = f"{i+1}: {text} ({confidence:.2f})"

        # Get text size for background rectangle
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1
        )

        # # Draw background rectangle for text
        # top_left = (box[0][0], box[0][1] - text_height - 10)
        # bottom_right = (box[0][0] + text_width, box[0][1])
        # cv2.rectangle(img_overlay, top_left, bottom_right, color, -1)

        # Draw text
        cv2.putText(
            img_overlay,
            label,
            (box[0][0], box[0][1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),  # White text
            1,
        )

    # Display the results
    plt.figure(figsize=(15, 10))

    # Image with OCR overlay
    plt.subplot(1, 2, 2)
    plt.imshow(cv2.cvtColor(img_overlay, cv2.COLOR_BGR2RGB))
    plt.title(f"OCR Results Overlay ({len(results)} regions detected)")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    # Save the overlay image
    overlay_output_path = "ocr_overlay_result.png"
    cv2.imwrite(overlay_output_path, img_overlay)
    print(f"Overlay image saved to: {overlay_output_path}")

else:
    print("No results to visualize or image not loaded.")

# %%
# Preprocess image: Convert to grayscale and enhance contrast
if img is not None:
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    print(f"Grayscale image shape: {gray.shape}")

    # Enhance contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization)
    # Initialize CLAHE (Contrast Limited Adaptive Histogram Equalization)
    # clipLimit: Threshold for contrast limiting. Higher values increase contrast.
    #            A common range is 2.0 to 4.0.
    # tileGridSize: Size of the grid for histogram equalization. Image is divided into
    #               this many regions. Smaller tiles can reveal more local contrast,
    #               but too small can amplify noise. (8,8) is a common default.
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Alternative: Simple thresholding for high contrast
    # You can experiment with different threshold values
    # Apply binary thresholding:
    # enhanced: The input image (grayscale, enhanced contrast).
    # 127: The threshold value. Pixels with intensity greater than this are set to maxValue.
    # 255: The maxValue. Pixels that pass the threshold are set to this value.
    # cv2.THRESH_BINARY: Thresholding type where pixels above the threshold are set to maxValue, and below are set to 0.
    _, binary = cv2.threshold(enhanced, 120, 255, cv2.THRESH_BINARY)

    # Display preprocessing results
    plt.figure(figsize=(18, 6))

    plt.subplot(1, 3, 1)
    plt.imshow(gray, cmap="gray")
    plt.title("Grayscale Image")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(enhanced, cmap="gray")
    plt.title("CLAHE Enhanced Contrast")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(binary, cmap="gray")
    plt.title("Binary Threshold")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    print("Preprocessing complete!")
else:
    print("Image not loaded, cannot preprocess.")

# %%


# Load your image
# img = cv2.imread('your_image_path.jpg') 

if img is not None:
    # 1. Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 2. Invert the image (Text/Lines become bright, background becomes dark)
    # This is required for morphological operations which work on bright pixels.
    gray_inv = cv2.bitwise_not(gray)

    # 3. Apply Adaptive Thresholding
    # This detects lines based on local contrast rather than global darkness.
    # It handles "faint borders" much better than a fixed threshold.
    # blockSize: Size of a pixel neighborhood (keep it odd, e.g., 15 or 19).
    # C: Constant subtracted from the mean (helps remove noise).
    binary = cv2.adaptiveThreshold(gray_inv, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 15, -2)

    # 4. Define Line Extraction Parameters
    # This determines the minimum length of a line to be detected.
    scale = 20  # Play with this. Higher = strictly longer lines.
    horizontal_size = int(binary.shape[1] / scale)
    vertical_size = int(binary.shape[0] / scale)

    # -----------------------------------------------------------
    # DETECT HORIZONTAL LINES
    # -----------------------------------------------------------
    # Create a kernel that is Wide and Short (e.g., 50x1)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horizontal_size, 1))
    
    # "Morphological Open": Erode (remove noise/text) then Dilate (restore line thickness)
    detected_h_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)
    
    # -----------------------------------------------------------
    # DETECT VERTICAL LINES
    # -----------------------------------------------------------
    # Create a kernel that is Tall and Thin (e.g., 1x50)
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vertical_size))
    
    # "Morphological Open"
    detected_v_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)

    # -----------------------------------------------------------
    # COMBINE & REFINE
    # -----------------------------------------------------------
    # Combine the masks
    table_mask = cv2.addWeighted(detected_h_lines, 1, detected_v_lines, 1, 0.0)
    
    # Dilate slightly to connect broken faint lines (Optional)
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    table_mask = cv2.dilate(table_mask, kernel_dilate, iterations=1)

    # -----------------------------------------------------------
    # VISUALIZATION & EXTRACTION
    # -----------------------------------------------------------
    
    # Find contours based on the mask (The robust way to get coordinates)
    # This replaces the manual loop over pixels
    contours_h, _ = cv2.findContours(detected_h_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours_v, _ = cv2.findContours(detected_v_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    
    # -------------------------------------------------------------------
    # 2. DATA ADAPTER (CONVERT TO FORMAT FOR CELL 9)
    # -------------------------------------------------------------------
    
    horizontal_lines_opt = []
    filtered_vertical_lines = [] # Naming matches your old code logic

    # Process Horizontal Contours -> Dictionary List
    for cnt in contours_h:
        x, y, w, h = cv2.boundingRect(cnt)
        # Filter noise: Must be significantly wider than tall
        if w > 50: 
            # We assume the line 'y' is the center of the contour
            center_y = y + h // 2
            horizontal_lines_opt.append({
                "start": (x, center_y),
                "end": (x + w, center_y),
                "length": w,
                "y": center_y
            })

    # Process Vertical Contours -> Dictionary List
    for cnt in contours_v:
        x, y, w, h = cv2.boundingRect(cnt)
        # Filter noise: Must be significantly taller than wide
        if h > 20: 
            # We assume the line 'x' is the center of the contour
            center_x = x + w // 2
            filtered_vertical_lines.append({
                "start": (center_x, y),
                "end": (center_x, y + h),
                "length": h,
                "x": center_x
            })

    # Create 'vertical_lines_opt' as a copy for compatibility if needed
    vertical_lines_opt = filtered_vertical_lines.copy()

    # -------------------------------------------------------------------
    # 3. VISUALIZATION AND PRINTS (FROM OLD CODE)
    # -------------------------------------------------------------------

    print(f"Optimized detection found:")
    print(f"  - {len(horizontal_lines_opt)} horizontal lines")
    print(f"  - {len(filtered_vertical_lines)} vertical lines")

    # Visualize the optimized results
    img_optimized = img.copy()

    # Draw horizontal lines in RED (thicker)
    for line in horizontal_lines_opt:
        cv2.line(img_optimized, line["start"], line["end"], (0, 0, 255), 3)

    # Draw filtered vertical lines in BLUE
    for line in filtered_vertical_lines:
        cv2.line(img_optimized, line["start"], line["end"], (255, 0, 0), 2)

    # Display final results
    plt.figure(figsize=(20, 8))

    plt.subplot(1, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(binary, cmap="gray")
    plt.title("Adaptive Binary Mask")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(cv2.cvtColor(img_optimized, cv2.COLOR_BGR2RGB))
    plt.title(f"Final Lines: {len(horizontal_lines_opt)}H + {len(filtered_vertical_lines)}V")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    # Print line details (The specific prints you wanted)
    print("\nDetected Horizontal Lines:")
    # Sort for cleaner printing (Top to Bottom)
    horizontal_lines_opt.sort(key=lambda x: x['y'])
    for i, line in enumerate(horizontal_lines_opt):
        print(f"  {i+1}: Row {line['y']}, X: {line['start'][0]} to {line['end'][0]} (length: {line['length']})")

    print("\nDetected Vertical Lines:")
    # Sort for cleaner printing (Left to Right)
    filtered_vertical_lines.sort(key=lambda x: x['x'])
    for i, line in enumerate(filtered_vertical_lines):
        print(f"  {i+1}: Col {line['x']}, Y: {line['start'][1]} to {line['end'][1]} (length: {line['length']})")

    # Save final result
    cv2.imwrite("final_line_detection.png", img_optimized)
    print("\nFinal result saved as: final_line_detection.png")
else:
    print("Image not loaded.")

# %%
# Post-processing: Clean and group nearby lines
def merge_nearby_horizontal_lines(horizontal_lines, max_row_diff=1):
    """Merge horizontal lines that are within max_row_diff rows of each other"""
    if not horizontal_lines:
        return []

    # Sort by row (y coordinate)
    sorted_lines = sorted(horizontal_lines, key=lambda l: l["y"])
    merged_lines = []

    i = 0
    while i < len(sorted_lines):
        current_line = sorted_lines[i].copy()

        # Look for nearby lines to merge
        j = i + 1
        while j < len(sorted_lines):
            next_line = sorted_lines[j]

            # Check if lines are close enough to merge
            if abs(next_line["y"] - current_line["y"]) <= max_row_diff:
                # Merge the lines - extend the range and combine lengths
                min_x = min(current_line["start"][0], next_line["start"][0])
                max_x = max(current_line["end"][0], next_line["end"][0])

                # Use the row of the longer line or the first one if equal
                merge_y = (
                    current_line["y"]
                    if current_line["length"] >= next_line["length"]
                    else next_line["y"]
                )

                current_line = {
                    "start": (min_x, merge_y),
                    "end": (max_x, merge_y),
                    "length": max_x - min_x + 1,
                    "y": merge_y,
                }
                j += 1
            else:
                break

        merged_lines.append(current_line)
        i = j if j > i + 1 else i + 1

    return merged_lines


def merge_nearby_vertical_lines(vertical_lines, max_col_diff=1):
    """Merge vertical lines that are within max_col_diff columns of each other"""
    if not vertical_lines:
        return []

    # Sort by column (x coordinate)
    sorted_lines = sorted(vertical_lines, key=lambda l: l["x"])
    merged_lines = []

    i = 0
    while i < len(sorted_lines):
        current_line = sorted_lines[i].copy()

        # Look for nearby lines to merge
        j = i + 1
        while j < len(sorted_lines):
            next_line = sorted_lines[j]

            # Check if lines are close enough to merge
            if abs(next_line["x"] - current_line["x"]) <= max_col_diff:
                # Merge the lines - extend the range and combine lengths
                min_y = min(current_line["start"][1], next_line["start"][1])
                max_y = max(current_line["end"][1], next_line["end"][1])

                # Use the column of the longer line or the first one if equal
                merge_x = (
                    current_line["x"]
                    if current_line["length"] >= next_line["length"]
                    else next_line["x"]
                )

                current_line = {
                    "start": (merge_x, min_y),
                    "end": (merge_x, max_y),
                    "length": max_y - min_y + 1,
                    "x": merge_x,
                }
                j += 1
            else:
                break

        merged_lines.append(current_line)
        i = j if j > i + 1 else i + 1

    return merged_lines

def filter_floating_vertical_lines(v_lines, h_lines, tolerance=10):
    """
    Removes vertical lines that do not connect to any horizontal line.
    This replaces the 'pixel-based' check with a 'coordinate-based' check.
    """
    valid_v_lines = []
    
    for v in v_lines:
        # 1. Trust long lines automatically (Main table borders)
        # Adjust 100 based on your image resolution
        if v['length'] > 100:
            valid_v_lines.append(v)
            continue
            
        # 2. For short lines (header dividers), check for intersections
        v_x = v['x']
        v_top = v['start'][1]
        v_bottom = v['end'][1]
        
        has_connection = False
        
        for h in h_lines:
            h_y = h['y']
            h_start_x = h['start'][0]
            h_end_x = h['end'][0]
            
            # Check if Vertical line is within the X-range of the Horizontal line
            # (with small tolerance for slight misalignment)
            if (h_start_x - tolerance) <= v_x <= (h_end_x + tolerance):
                
                # Check Top Connection: Is the top of V close to H?
                if abs(v_top - h_y) <= tolerance:
                    has_connection = True
                    break
                
                # Check Bottom Connection: Is the bottom of V close to H?
                if abs(v_bottom - h_y) <= tolerance:
                    has_connection = True
                    break
                
                # Check Crossing: Does V go through H?
                if v_top < h_y and v_bottom > h_y:
                    has_connection = True
                    break

        if has_connection:
            valid_v_lines.append(v)
        # else: It's a signature stroke or noise -> Dropped
            
    return valid_v_lines

# Apply post-processing to merge nearby lines
print("=" * 60)
print("POST-PROCESSING: Merging nearby lines...")
print("=" * 60)

print(f"Before processing:")
print(f"  - {len(horizontal_lines_opt)} horizontal lines")
print(f"  - {len(filtered_vertical_lines)} vertical lines")

# Merge nearby lines
merged_horizontal_lines = merge_nearby_horizontal_lines(
    horizontal_lines_opt, max_row_diff=10
)
merged_vertical_lines = merge_nearby_vertical_lines(
    filtered_vertical_lines, max_col_diff=5
)

print(f"\nAfter merging:")
print(f"  - {len(merged_horizontal_lines)} horizontal lines")
print(f"  - {len(merged_vertical_lines)} vertical lines")

# 3. FILTER FLOATING VERTICALS (The Fix)
# Now that horizontals are solid, we check if the short verticals touch them.
merged_vertical_lines = filter_floating_vertical_lines(
    merged_vertical_lines, merged_horizontal_lines, tolerance=15
)

print(f"After Filtering Floating Lines:")
print(f"  - {len(merged_vertical_lines)} vertical lines (Signature strokes removed)")

# Visualize the cleaned results
img_cleaned = img.copy()

# Draw merged horizontal lines in RED (thicker)
for line in merged_horizontal_lines:
    cv2.line(img_cleaned, line["start"], line["end"], (0, 0, 255), 3)

# Draw merged vertical lines in BLUE
for line in merged_vertical_lines:
    cv2.line(img_cleaned, line["start"], line["end"], (255, 0, 0), 2)

# Display comparison
plt.figure(figsize=(20, 10))

plt.subplot(2, 2, 1)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(cv2.cvtColor(img_optimized, cv2.COLOR_BGR2RGB))
plt.title(
    f"Before Merging: {len(horizontal_lines_opt)}H + {len(filtered_vertical_lines)}V"
)
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(cv2.cvtColor(img_cleaned, cv2.COLOR_BGR2RGB))
plt.title(
    f"After Merging: {len(merged_horizontal_lines)}H + {len(merged_vertical_lines)}V"
)
plt.axis("off")

plt.subplot(2, 2, 4)
# Show difference visualization
diff_img = img.copy()
# Draw original lines in light gray
for line in horizontal_lines_opt:
    cv2.line(diff_img, line["start"], line["end"], (128, 128, 128), 1)
for line in filtered_vertical_lines:
    cv2.line(diff_img, line["start"], line["end"], (128, 128, 128), 1)
# Draw merged lines in bright colors
for line in merged_horizontal_lines:
    cv2.line(diff_img, line["start"], line["end"], (0, 0, 255), 3)
for line in merged_vertical_lines:
    cv2.line(diff_img, line["start"], line["end"], (255, 0, 0), 2)

plt.imshow(cv2.cvtColor(diff_img, cv2.COLOR_BGR2RGB))
plt.title("Comparison: Original (gray) vs Merged (colored)")
plt.axis("off")

plt.tight_layout()
plt.show()

# Print cleaned line details
print("\n" + "=" * 60)
print("CLEANED HORIZONTAL LINES:")
print("=" * 60)
for i, line in enumerate(merged_horizontal_lines):
    print(
        f"  {i+1}: Row {line['y']}, X: {line['start'][0]} to {line['end'][0]} (length: {line['length']})"
    )

print("\n" + "=" * 60)
print("CLEANED VERTICAL LINES:")
print("=" * 60)
for i, line in enumerate(merged_vertical_lines):
    print(
        f"  {i+1}: Col {line['x']}, Y: {line['start'][1]} to {line['end'][1]} (length: {line['length']})"
    )

# Save cleaned result
cv2.imwrite("cleaned_line_detection.png", img_cleaned)
print(f"\nCleaned result saved as: cleaned_line_detection.png")

print("\n" + "=" * 60)
print("SUMMARY:")
print("=" * 60)
print(
    f"Lines reduced from {len(horizontal_lines_opt) + len(filtered_vertical_lines)} to {len(merged_horizontal_lines) + len(merged_vertical_lines)}"
)
print(
    f"Horizontal: {len(horizontal_lines_opt)} → {len(merged_horizontal_lines)} (reduced by {len(horizontal_lines_opt) - len(merged_horizontal_lines)})"
)
print(
    f"Vertical: {len(filtered_vertical_lines)} → {len(merged_vertical_lines)} (reduced by {len(filtered_vertical_lines) - len(merged_vertical_lines)})"
)

# %%
def infer_missing_borders(
    img, horizontal_lines, vertical_lines, ocr_results, edge_margin=50
):
    """
    Infer missing table borders using OCR bounding boxes and image dimensions.
    Adds synthetic border lines if edges are missing.
    """
    height, width = img.shape[:2]

    # Calculate content bounds from OCR results
    if ocr_results:
        all_x_coords = []
        all_y_coords = []
        for box, (text, confidence) in ocr_results:
            box_array = np.array(box)
            all_x_coords.extend(box_array[:, 0])
            all_y_coords.extend(box_array[:, 1])

        leftmost_content = int(np.min(all_x_coords)) if all_x_coords else 0
        rightmost_content = int(np.max(all_x_coords)) if all_x_coords else width
        topmost_content = int(np.min(all_y_coords)) if all_y_coords else 0
        bottommost_content = int(np.max(all_y_coords)) if all_y_coords else height
    else:
        leftmost_content = 0
        rightmost_content = width
        topmost_content = 0
        bottommost_content = height

    updated_h_lines = list(horizontal_lines)
    updated_v_lines = list(vertical_lines)

    # Check for missing left border
    has_left_border = any(line["x"] < edge_margin for line in vertical_lines)
    if not has_left_border:
        border_x = max(0, leftmost_content - 10)
        print(f"Inferring missing LEFT border at x={border_x}")
        updated_v_lines.append(
            {
                "start": (border_x, 0),
                "end": (border_x, height),
                "length": height,
                "x": border_x,
                "inferred": True,
            }
        )

    # Check for missing right border
    has_right_border = any(line["x"] > width - edge_margin for line in vertical_lines)
    if not has_right_border:
        border_x = min(width, rightmost_content + 10)
        print(f"Inferring missing RIGHT border at x={border_x}")
        updated_v_lines.append(
            {
                "start": (border_x, 0),
                "end": (border_x, height),
                "length": height,
                "x": border_x,
                "inferred": True,
            }
        )

    # Check for missing top border
    has_top_border = any(line["y"] < edge_margin for line in horizontal_lines)
    if not has_top_border:
        border_y = max(0, topmost_content - 10)
        print(f"Inferring missing TOP border at y={border_y}")
        updated_h_lines.append(
            {
                "start": (0, border_y),
                "end": (width, border_y),
                "length": width,
                "y": border_y,
                "inferred": True,
            }
        )

    # Check for missing bottom border
    has_bottom_border = any(
        line["y"] > height - edge_margin for line in horizontal_lines
    )
    if not has_bottom_border:
        border_y = min(height, bottommost_content + 10)
        print(f"Inferring missing BOTTOM border at y={border_y}")
        updated_h_lines.append(
            {
                "start": (0, border_y),
                "end": (width, border_y),
                "length": width,
                "y": border_y,
                "inferred": True,
            }
        )

    return updated_h_lines, updated_v_lines


def find_line_intersections_fuzzy(horizontal_lines, vertical_lines, tolerance=10):
    """
    Find intersection points between horizontal and vertical lines with fuzzy tolerance.
    Allows for small gaps and misalignments.
    """
    intersections = []

    for h_idx, h_line in enumerate(horizontal_lines):
        h_y = h_line["y"]
        h_x_start = h_line["start"][0]
        h_x_end = h_line["end"][0]

        for v_idx, v_line in enumerate(vertical_lines):
            v_x = v_line["x"]
            v_y_start = v_line["start"][1]
            v_y_end = v_line["end"][1]

            # Check if lines intersect with tolerance
            x_intersects = h_x_start - tolerance <= v_x <= h_x_end + tolerance
            y_intersects = v_y_start - tolerance <= h_y <= v_y_end + tolerance

            if x_intersects and y_intersects:
                intersection = {
                    "point": (v_x, h_y),
                    "horizontal_line_idx": h_idx,
                    "vertical_line_idx": v_idx,
                    "horizontal_y": h_y,
                    "vertical_x": v_x,
                }
                intersections.append(intersection)

    return intersections


# Infer missing borders using OCR results
print("\n" + "=" * 60)
print("INFERRING MISSING BORDERS:")
print("=" * 60)
complete_horizontal_lines, complete_vertical_lines = infer_missing_borders(
    img, merged_horizontal_lines, merged_vertical_lines, results, edge_margin=50
)

print(f"\nLines after border inference:")
print(
    f"  - Horizontal: {len(merged_horizontal_lines)} → {len(complete_horizontal_lines)}"
)
print(f"  - Vertical: {len(merged_vertical_lines)} → {len(complete_vertical_lines)}")

# %%
# Find intersections between horizontal and vertical lines with fuzzy tolerance
def find_line_intersections(horizontal_lines, vertical_lines):
    """Find intersection points between horizontal and vertical lines"""
    return find_line_intersections_fuzzy(horizontal_lines, vertical_lines, tolerance=10)


# Find all intersections using complete lines (with inferred borders) and fuzzy tolerance
intersections = find_line_intersections(
    complete_horizontal_lines, complete_vertical_lines
)

print("\n" + "=" * 60)
print("LINE INTERSECTIONS (with fuzzy tolerance):")
print("=" * 60)
print(f"Found {len(intersections)} intersection points")

# Print intersection details
for i, intersection in enumerate(intersections):
    point = intersection["point"]
    h_idx = intersection["horizontal_line_idx"]
    v_idx = intersection["vertical_line_idx"]
    print(f"  {i+1}: Point ({point[0]}, {point[1]}) - H{h_idx+1} × V{v_idx+1}")

# Draw intersections and complete lines on the image
img_with_intersections = img.copy()

# Draw complete horizontal lines (including inferred borders)
for line in complete_horizontal_lines:
    color = (
        (255, 128, 0) if line.get("inferred", False) else (0, 0, 255)
    )  # Orange for inferred, Red for detected
    thickness = 2 if line.get("inferred", False) else 3
    cv2.line(img_with_intersections, line["start"], line["end"], color, thickness)

# Draw complete vertical lines (including inferred borders)
for line in complete_vertical_lines:
    color = (
        (255, 128, 0) if line.get("inferred", False) else (255, 0, 0)
    )  # Orange for inferred, Blue for detected
    thickness = 2 if line.get("inferred", False) else 2
    cv2.line(img_with_intersections, line["start"], line["end"], color, thickness)

# Draw intersection points as circles
for intersection in intersections:
    point = intersection["point"]
    cv2.circle(
        img_with_intersections, point, 5, (0, 255, 255), -1
    )  # Yellow filled circles

# Display the result
plt.figure(figsize=(15, 10))

plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(img_cleaned, cv2.COLOR_BGR2RGB))
plt.title(
    f"Original Detected: {len(merged_horizontal_lines)}H + {len(merged_vertical_lines)}V"
)
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(cv2.cvtColor(img_with_intersections, cv2.COLOR_BGR2RGB))
plt.title(
    f"Complete Grid: {len(complete_horizontal_lines)}H + {len(complete_vertical_lines)}V + {len(intersections)} intersections"
)
plt.axis("off")

plt.tight_layout()
plt.show()

# Save the result with intersections
cv2.imwrite("line_intersections.png", img_with_intersections)
print(f"\nResult with intersections saved as: line_intersections.png")
print(f"Legend: Orange lines = Inferred borders, Red/Blue = Detected lines")

# Additional analysis: Create intersection matrix
print("\n" + "=" * 60)
print("INTERSECTION MATRIX:")
print("=" * 60)

# Create a matrix showing which lines intersect
intersection_matrix = []
for h_idx in range(len(complete_horizontal_lines)):
    row = []
    for v_idx in range(len(complete_vertical_lines)):
        # Check if this horizontal and vertical line intersect
        intersects = any(
            inter["horizontal_line_idx"] == h_idx
            and inter["vertical_line_idx"] == v_idx
            for inter in intersections
        )
        row.append("X" if intersects else ".")
    intersection_matrix.append(row)

# Print the matrix
print("H\\V", end=" ")
for v_idx in range(len(complete_vertical_lines)):
    print("2d", end=" ")
print()

for h_idx, row in enumerate(intersection_matrix):
    print("2d", end=" ")
    for cell in row:
        print(cell, end="  ")
    print()


# %%
# Build table structure from intersections
def build_table_structure(horizontal_lines, vertical_lines, intersections):
    """
    Build a table grid structure from line intersections.
    Returns a grid with cell boundaries.
    """
    # Sort horizontal lines by y coordinate (top to bottom)
    sorted_h_lines = sorted(horizontal_lines, key=lambda l: l["y"])
    # Sort vertical lines by x coordinate (left to right)
    sorted_v_lines = sorted(vertical_lines, key=lambda l: l["x"])

    # Create a mapping of line indices to sorted positions
    h_line_to_row = {
        i: idx
        for idx, line in enumerate(sorted_h_lines)
        for i, orig_line in enumerate(horizontal_lines)
        if orig_line["y"] == line["y"]
    }
    v_line_to_col = {
        i: idx
        for idx, line in enumerate(sorted_v_lines)
        for i, orig_line in enumerate(vertical_lines)
        if orig_line["x"] == line["x"]
    }

    # Build grid of cells (defined by corner intersections)
    # A cell exists between row i and row i+1, and col j and col j+1
    num_rows = len(sorted_h_lines) - 1  # Cells between lines
    num_cols = len(sorted_v_lines) - 1  # Cells between lines

    print(f"\nTable structure: {num_rows} rows × {num_cols} columns")

    # Create cell grid with boundaries
    cells = []
    for row_idx in range(num_rows):
        row_cells = []
        for col_idx in range(num_cols):
            # Cell boundaries
            top_y = sorted_h_lines[row_idx]["y"]
            bottom_y = sorted_h_lines[row_idx + 1]["y"]
            left_x = sorted_v_lines[col_idx]["x"]
            right_x = sorted_v_lines[col_idx + 1]["x"]

            cell = {
                "row": row_idx,
                "col": col_idx,
                "top_y": top_y,
                "bottom_y": bottom_y,
                "left_x": left_x,
                "right_x": right_x,
                "center_x": (left_x + right_x) // 2,
                "center_y": (top_y + bottom_y) // 2,
                "width": right_x - left_x,
                "height": bottom_y - top_y,
                "text": "",
                "confidence": 0.0,
            }
            row_cells.append(cell)
        cells.append(row_cells)

    return cells, sorted_h_lines, sorted_v_lines


# Build the table structure using complete lines (with inferred borders)
table_cells, sorted_h_lines, sorted_v_lines = build_table_structure(
    complete_horizontal_lines, complete_vertical_lines, intersections
)

print(
    f"Table grid created: {len(table_cells)} rows × {len(table_cells[0]) if table_cells else 0} columns"
)

# Visualize the cell grid
img_grid = img.copy()

# Draw grid with cell numbers
for row_idx, row in enumerate(table_cells):
    for col_idx, cell in enumerate(row):
        # Draw cell rectangle
        top_left = (cell["left_x"], cell["top_y"])
        bottom_right = (cell["right_x"], cell["bottom_y"])
        cv2.rectangle(img_grid, top_left, bottom_right, (0, 255, 0), 2)

        # Draw cell center point
        center = (cell["center_x"], cell["center_y"])
        cv2.circle(img_grid, center, 3, (255, 0, 0), -1)

        # Add cell label
        label = f"R{row_idx}C{col_idx}"
        cv2.putText(
            img_grid,
            label,
            (cell["left_x"] + 5, cell["top_y"] + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 0, 255),
            1,
        )

plt.figure(figsize=(15, 10))
plt.imshow(cv2.cvtColor(img_grid, cv2.COLOR_BGR2RGB))
plt.title(f"Table Grid: {len(table_cells)} rows × {len(table_cells[0])} columns")
plt.axis("off")
plt.show()

print("\nCell grid visualization complete!")

# %%
def sort_ocr_regions_reading_order(ocr_results, line_threshold=10):
    """
    Sort OCR regions in proper reading order: top-to-bottom, left-to-right.
    Groups regions into lines based on vertical proximity, then sorts within lines.

    Args:
        ocr_results: List of (box, (text, confidence)) tuples
        line_threshold: Maximum vertical distance (pixels) to consider regions on same line

    Returns:
        Sorted list of OCR results with line grouping
    """
    if not ocr_results:
        return []

    # Extract center coordinates for each region
    regions_with_coords = []
    for idx, (box, (text, confidence)) in enumerate(ocr_results):
        box_array = np.array(box)
        center_x = np.mean(box_array[:, 0])
        center_y = np.mean(box_array[:, 1])
        min_y = np.min(box_array[:, 1])
        max_y = np.max(box_array[:, 1])

        regions_with_coords.append(
            {
                "idx": idx,
                "box": box,
                "text": text,
                "confidence": confidence,
                "center_x": center_x,
                "center_y": center_y,
                "min_y": min_y,
                "max_y": max_y,
            }
        )

    # Sort by vertical position first (top to bottom)
    regions_with_coords.sort(key=lambda r: r["center_y"])

    # Group into lines based on vertical proximity
    lines = []
    current_line = [regions_with_coords[0]]

    for region in regions_with_coords[1:]:
        # Check if this region is on the same line as the current line
        last_region = current_line[-1]

        # Consider them on same line if vertical centers are close
        # OR if bounding boxes overlap vertically
        vertical_distance = abs(region["center_y"] - last_region["center_y"])
        vertical_overlap = not (
            region["min_y"] > last_region["max_y"]
            or region["max_y"] < last_region["min_y"]
        )

        if vertical_distance <= line_threshold or vertical_overlap:
            current_line.append(region)
        else:
            # Start a new line
            lines.append(current_line)
            current_line = [region]

    # Don't forget the last line
    if current_line:
        lines.append(current_line)

    # Sort each line left-to-right and reconstruct OCR results
    sorted_results = []
    for line in lines:
        line.sort(key=lambda r: r["center_x"])
        for region in line:
            sorted_results.append(
                (region["box"], (region["text"], region["confidence"]))
            )

    return sorted_results


def map_ocr_to_cells(ocr_results, table_cells, line_threshold=10):
    """
    Map OCR text regions to table cells based on bounding box overlap.
    Preserves proper reading order and adds line breaks for multi-line cells.

    Args:
        ocr_results: List of (box, (text, confidence)) tuples
        table_cells: 2D list of cell dictionaries
        line_threshold: Maximum vertical distance to consider text on same line
    """
    # Sort OCR results in proper reading order
    sorted_ocr_results = sort_ocr_regions_reading_order(ocr_results, line_threshold)

    # Flatten cell grid for easier processing
    all_cells = []
    for row in table_cells:
        all_cells.extend(row)

    print(
        f"\nMapping {len(sorted_ocr_results)} OCR regions to {len(all_cells)} cells..."
    )

    # Group OCR results by cell for line break handling
    cell_ocr_groups = {id(cell): [] for row in table_cells for cell in row}

    for ocr_idx, (box, (text, confidence)) in enumerate(sorted_ocr_results):
        # Calculate OCR bounding box center and extent
        box_array = np.array(box)
        ocr_center_x = int(np.mean(box_array[:, 0]))
        ocr_center_y = int(np.mean(box_array[:, 1]))
        ocr_min_x = int(np.min(box_array[:, 0]))
        ocr_max_x = int(np.max(box_array[:, 0]))
        ocr_min_y = int(np.min(box_array[:, 1]))
        ocr_max_y = int(np.max(box_array[:, 1]))

        # Find best matching cell(s)
        best_cells = []

        for cell in all_cells:
            # Check if OCR center is within cell
            center_in_cell = (
                cell["left_x"] <= ocr_center_x <= cell["right_x"]
                and cell["top_y"] <= ocr_center_y <= cell["bottom_y"]
            )

            # Calculate overlap area
            overlap_left = max(cell["left_x"], ocr_min_x)
            overlap_right = min(cell["right_x"], ocr_max_x)
            overlap_top = max(cell["top_y"], ocr_min_y)
            overlap_bottom = min(cell["bottom_y"], ocr_max_y)

            if overlap_right > overlap_left and overlap_bottom > overlap_top:
                overlap_area = (overlap_right - overlap_left) * (
                    overlap_bottom - overlap_top
                )
                ocr_area = (ocr_max_x - ocr_min_x) * (ocr_max_y - ocr_min_y)
                overlap_ratio = overlap_area / ocr_area if ocr_area > 0 else 0

                if overlap_ratio > 0.3:  # At least 30% overlap
                    best_cells.append(
                        {
                            "cell": cell,
                            "overlap_ratio": overlap_ratio,
                            "center_in_cell": center_in_cell,
                        }
                    )

        # Sort by overlap ratio and center preference
        best_cells.sort(
            key=lambda x: (x["center_in_cell"], x["overlap_ratio"]), reverse=True
        )

        # Assign text to best matching cell(s)
        if best_cells:
            best_cell = best_cells[0]["cell"]
            cell_id = id(best_cell)

            # Store OCR region with cell for later line break processing
            cell_ocr_groups[cell_id].append(
                {
                    "text": text,
                    "confidence": confidence,
                    "center_y": ocr_center_y,
                    "center_x": ocr_center_x,
                    "box": box,
                }
            )

            print(
                f"  OCR {ocr_idx+1} '{text[:30]}...' → Cell R{best_cell['row']}C{best_cell['col']} (overlap: {best_cells[0]['overlap_ratio']:.2f})"
            )
        else:
            print(f"  OCR {ocr_idx+1} '{text[:30]}...' → No matching cell found!")

    # Now process each cell and combine text with proper line breaks
    for cell in all_cells:
        cell_id = id(cell)
        ocr_regions = cell_ocr_groups[cell_id]

        if not ocr_regions:
            continue

        # Group regions into lines within this cell
        if len(ocr_regions) == 1:
            cell["text"] = ocr_regions[0]["text"]
            cell["confidence"] = ocr_regions[0]["confidence"]
        else:
            # Sort by vertical position first, then horizontal
            ocr_regions.sort(key=lambda r: (r["center_y"], r["center_x"]))

            lines = []
            current_line = [ocr_regions[0]]

            for region in ocr_regions[1:]:
                vertical_distance = abs(
                    region["center_y"] - current_line[-1]["center_y"]
                )

                if vertical_distance <= line_threshold:
                    current_line.append(region)
                else:
                    lines.append(current_line)
                    current_line = [region]

            if current_line:
                lines.append(current_line)

            # Combine text with line breaks
            text_parts = []
            confidences = []

            for line in lines:
                # Sort line left-to-right
                line.sort(key=lambda r: r["center_x"])
                line_text = " ".join(r["text"] for r in line)
                text_parts.append(line_text)
                confidences.extend(r["confidence"] for r in line)

            cell["text"] = "\n".join(text_parts)
            cell["confidence"] = np.mean(confidences) if confidences else 0

    return table_cells


# Map OCR results to cells
table_cells_with_text = map_ocr_to_cells(results, table_cells)

# Visualize cells with text
img_with_text = img.copy()

for row in table_cells_with_text:
    for cell in row:
        # Draw cell rectangle
        top_left = (cell["left_x"], cell["top_y"])
        bottom_right = (cell["right_x"], cell["bottom_y"])

        # Color based on whether cell has text
        color = (0, 255, 0) if cell["text"] else (128, 128, 128)
        cv2.rectangle(img_with_text, top_left, bottom_right, color, 2)

        # Draw text if present
        if cell["text"]:
            # Add text with background (show first line only)
            text_lines = cell["text"].split("\n")
            text_display = (
                text_lines[0][:15] + "..." if len(text_lines[0]) > 15 else text_lines[0]
            )
            cv2.putText(
                img_with_text,
                text_display,
                (cell["left_x"] + 5, cell["center_y"]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 0, 0),
                1,
            )

plt.figure(figsize=(15, 10))
plt.imshow(cv2.cvtColor(img_with_text, cv2.COLOR_BGR2RGB))
plt.title("Table Cells with OCR Text")
plt.axis("off")
plt.show()

print("\nOCR mapping complete!")

# %%
# Detect merged cells by analyzing missing grid lines
def detect_merged_cells(table_cells, horizontal_lines, vertical_lines, intersections):
    """
    Detect merged cells by checking for missing internal grid lines.
    A merged cell spans multiple grid positions.
    """
    print("\n" + "=" * 60)
    print("DETECTING MERGED CELLS:")
    print("=" * 60)

    # Create intersection lookup for fast checking
    intersection_set = set()
    for inter in intersections:
        intersection_set.add((inter["vertical_x"], inter["horizontal_y"]))

    # Track which cells are part of merged regions
    merged_regions = []
    processed_cells = set()

    num_rows = len(table_cells)
    num_cols = len(table_cells[0]) if table_cells else 0

    for start_row in range(num_rows):
        for start_col in range(num_cols):
            cell_id = (start_row, start_col)

            if cell_id in processed_cells:
                continue

            start_cell = table_cells[start_row][start_col]

            # Try to find the extent of a merged region starting from this cell
            # Check how far we can extend to the right
            max_col = start_col
            for col in range(start_col + 1, num_cols):
                # Check if there's a vertical line between these columns at this row
                check_x = table_cells[start_row][col]["left_x"]
                check_y = start_cell["center_y"]

                # Look for vertical line near this x coordinate
                has_line = any(
                    abs(v_line["x"] - check_x) <= 2
                    and v_line["start"][1] <= check_y <= v_line["end"][1]
                    for v_line in vertical_lines
                )

                if has_line:
                    break
                max_col = col

            # Check how far we can extend downward
            max_row = start_row
            for row in range(start_row + 1, num_rows):
                # Check if there's a horizontal line between these rows at this column
                check_y = table_cells[row][start_col]["top_y"]
                check_x = start_cell["center_x"]

                # Look for horizontal line near this y coordinate
                has_line = any(
                    abs(h_line["y"] - check_y) <= 2
                    and h_line["start"][0] <= check_x <= h_line["end"][0]
                    for h_line in horizontal_lines
                )

                if has_line:
                    break
                max_row = row

            # If we found a merged region (spans more than 1 cell)
            if max_row > start_row or max_col > start_col:
                rowspan = max_row - start_row + 1
                colspan = max_col - start_col + 1

                # Collect text from all cells in merged region
                merged_text = []
                merged_confidence = []

                for r in range(start_row, max_row + 1):
                    for c in range(start_col, max_col + 1):
                        cell = table_cells[r][c]
                        if cell["text"]:
                            merged_text.append(cell["text"])
                            merged_confidence.append(cell["confidence"])
                        processed_cells.add((r, c))

                merged_region = {
                    "start_row": start_row,
                    "start_col": start_col,
                    "end_row": max_row,
                    "end_col": max_col,
                    "rowspan": rowspan,
                    "colspan": colspan,
                    "text": " ".join(merged_text),
                    "confidence": (
                        np.mean(merged_confidence) if merged_confidence else 0.0
                    ),
                }

                merged_regions.append(merged_region)

                print(
                    f"  Merged cell: R{start_row}C{start_col} to R{max_row}C{max_col} "
                    + f"(rowspan={rowspan}, colspan={colspan}) → '{merged_region['text'][:40]}...'"
                )
            else:
                processed_cells.add(cell_id)

    print(f"\nTotal merged regions found: {len(merged_regions)}")

    return merged_regions


# Detect merged cells using complete lines (with inferred borders)
merged_regions = detect_merged_cells(
    table_cells_with_text,
    complete_horizontal_lines,
    complete_vertical_lines,
    intersections,
)

# Visualize merged cells
img_merged = img.copy()

# Draw all cells first
for row in table_cells_with_text:
    for cell in row:
        top_left = (cell["left_x"], cell["top_y"])
        bottom_right = (cell["right_x"], cell["bottom_y"])
        cv2.rectangle(img_merged, top_left, bottom_right, (200, 200, 200), 1)

# Highlight merged regions
colors = [
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
    (255, 255, 0),
    (255, 0, 255),
    (0, 255, 255),
]
for idx, region in enumerate(merged_regions):
    color = colors[idx % len(colors)]

    start_cell = table_cells_with_text[region["start_row"]][region["start_col"]]
    end_cell = table_cells_with_text[region["end_row"]][region["end_col"]]

    top_left = (start_cell["left_x"], start_cell["top_y"])
    bottom_right = (end_cell["right_x"], end_cell["bottom_y"])

    # Draw thick rectangle for merged cell
    cv2.rectangle(img_merged, top_left, bottom_right, color, 3)

    # Add label
    label = f"{region['rowspan']}×{region['colspan']}"
    cv2.putText(
        img_merged,
        label,
        (top_left[0] + 5, top_left[1] + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2,
    )

plt.figure(figsize=(15, 10))
plt.imshow(cv2.cvtColor(img_merged, cv2.COLOR_BGR2RGB))
plt.title(f"Merged Cells Detection ({len(merged_regions)} merged regions)")
plt.axis("off")
plt.show()

cv2.imwrite("merged_cells_detection.png", img_merged)
print("\nMerged cells visualization saved!")

# %%
# Generate HTML table with merged cells
def generate_html_table(table_cells, merged_regions):
    """
    Generate HTML table with proper handling of merged cells (rowspan/colspan).
    """
    num_rows = len(table_cells)
    num_cols = len(table_cells[0]) if table_cells else 0

    # Create a map of merged regions for quick lookup
    merged_map = {}
    for region in merged_regions:
        for r in range(region["start_row"], region["end_row"] + 1):
            for c in range(region["start_col"], region["end_col"] + 1):
                merged_map[(r, c)] = region

    # Track which cells to skip (they're part of a merged cell)
    skip_cells = set()
    for region in merged_regions:
        for r in range(region["start_row"], region["end_row"] + 1):
            for c in range(region["start_col"], region["end_col"] + 1):
                if r != region["start_row"] or c != region["start_col"]:
                    skip_cells.add((r, c))

    # Generate HTML
    html = []
    html.append("<!DOCTYPE html>")
    html.append("<html>")
    html.append("<head>")
    html.append('  <meta charset="UTF-8">')
    html.append("  <title>Extracted Table</title>")
    html.append("  <style>")
    html.append("    table { border-collapse: collapse; width: 100%; margin: 20px; }")
    html.append(
        "    th, td { border: 1px solid #333; padding: 8px; text-align: left;color: black; }"
    )
    html.append("    th { background-color: #f2f2f2; font-weight: bold; color: black; }")
    html.append("    .merged-cell { background-color: #ffffcc; }")
    html.append("    .confidence-low { background-color: #ffcccc; }")
    html.append("    .confidence-high { background-color: #ccffcc; }")
    html.append("  </style>")
    html.append("</head>")
    html.append("<body>")
    html.append("  <h1>Extracted Table</h1>")
    html.append("  <table>")

    # Generate table rows
    for row_idx in range(num_rows):
        html.append("    <tr>")

        for col_idx in range(num_cols):
            # Skip if this cell is part of a merged cell (but not the starting cell)
            if (row_idx, col_idx) in skip_cells:
                continue

            cell = table_cells[row_idx][col_idx]

            # Check if this cell is the start of a merged region
            if (row_idx, col_idx) in merged_map:
                region = merged_map[(row_idx, col_idx)]

                # Only output if this is the starting cell of the merged region
                if row_idx == region["start_row"] and col_idx == region["start_col"]:
                    rowspan = region["rowspan"]
                    colspan = region["colspan"]
                    text = region["text"]
                    confidence = region["confidence"]

                    # Determine cell tag (th for first row, td otherwise)
                    tag = "th" if row_idx == 0 else "td"

                    # Add classes based on properties
                    classes = ["merged-cell"]
                    if confidence > 0.8:
                        classes.append("confidence-high")
                    elif confidence < 0.5:
                        classes.append("confidence-low")

                    class_str = " ".join(classes)

                    # Build cell HTML
                    attrs = []
                    if rowspan > 1:
                        attrs.append(f'rowspan="{rowspan}"')
                    if colspan > 1:
                        attrs.append(f'colspan="{colspan}"')
                    if class_str:
                        attrs.append(f'class="{class_str}"')

                    attr_str = " " + " ".join(attrs) if attrs else ""
                    html.append(f"      <{tag}{attr_str}>{text}</{tag}>")
            else:
                # Regular cell (not merged)
                text = cell["text"]
                confidence = cell["confidence"]

                # Determine cell tag
                tag = "th" if row_idx == 0 else "td"

                # Add classes based on confidence
                classes = []
                if confidence > 0.8:
                    classes.append("confidence-high")
                elif confidence < 0.5 and text:
                    classes.append("confidence-low")

                class_str = f' class="{" ".join(classes)}"' if classes else ""

                html.append(f"      <{tag}{class_str}>{text}</{tag}>")

        html.append("    </tr>")

    html.append("  </table>")
    html.append('  <div style="margin: 20px;">')
    html.append("    <h3>Legend:</h3>")
    html.append(
        '    <p><span style="background-color: #ffffcc; padding: 5px;">Yellow</span> - Merged cells</p>'
    )
    html.append(
        '    <p><span style="background-color: #ccffcc; padding: 5px;">Green</span> - High confidence (>0.8)</p>'
    )
    html.append(
        '    <p><span style="background-color: #ffcccc; padding: 5px;">Red</span> - Low confidence (<0.5)</p>'
    )
    html.append("  </div>")
    html.append("</body>")
    html.append("</html>")

    return "\n".join(html)


# Generate HTML table
html_output = generate_html_table(table_cells_with_text, merged_regions)

# Save to file
output_file = "extracted_table.html"
with open(output_file, "w", encoding="utf-8") as f:
    f.write(html_output)

print(f"HTML table saved to: {output_file}")
print(f"\nTable summary:")
print(f"  - Rows: {len(table_cells_with_text)}")
print(f"  - Columns: {len(table_cells_with_text[0]) if table_cells_with_text else 0}")
print(f"  - Merged cells: {len(merged_regions)}")
print(
    f"  - Total cells with text: {sum(1 for row in table_cells_with_text for cell in row if cell['text'])}"
)

# Display a preview of the HTML
print("\n" + "=" * 60)
print("HTML PREVIEW (first 30 lines):")
print("=" * 60)
html_lines = html_output.split("\n")
for i, line in enumerate(html_lines[:30]):
    print(line)
print("...")
print(f"\nTotal HTML lines: {len(html_lines)}")


# %%
# Optional: Display the HTML table in the notebook (if IPython is available)
try:
    from IPython.display import HTML, display

    print("Rendering HTML table in notebook...")
    display(HTML(html_output))
    print("\n✓ HTML table rendered above!")

except ImportError:
    print("IPython not available. HTML saved to file only.")
    print(f"Open {output_file} in a web browser to view the table.")


# Also create a simple text representation of the table
def create_text_table(table_cells, merged_regions):
    """Create a simple text representation of the table for quick viewing"""
    num_rows = len(table_cells)
    num_cols = len(table_cells[0]) if table_cells else 0

    # Create merged cell map
    merged_map = {}
    for region in merged_regions:
        for r in range(region["start_row"], region["end_row"] + 1):
            for c in range(region["start_col"], region["end_col"] + 1):
                merged_map[(r, c)] = region

    text_lines = []
    text_lines.append("\n" + "=" * 80)
    text_lines.append("TEXT TABLE REPRESENTATION:")
    text_lines.append("=" * 80)

    for row_idx in range(num_rows):
        row_text = []
        for col_idx in range(num_cols):
            cell = table_cells[row_idx][col_idx]

            # Check if merged
            if (row_idx, col_idx) in merged_map:
                region = merged_map[(row_idx, col_idx)]
                if row_idx == region["start_row"] and col_idx == region["start_col"]:
                    text = region["text"][:20]
                    marker = f"[{region['rowspan']}×{region['colspan']}]"
                    row_text.append(f"{text:20s} {marker}")
                else:
                    row_text.append(" " * 20 + " [--]")
            else:
                text = cell["text"][:20] if cell["text"] else ""
                row_text.append(f"{text:20s}")

        text_lines.append(" | ".join(row_text))
        text_lines.append("-" * 80)

    return "\n".join(text_lines)


text_table = create_text_table(table_cells_with_text, merged_regions)
print(text_table)


