"""
Table Recognition Pipeline Visualization Script
Processes an image through each step and saves visualization outputs
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from pathlib import Path

# Add paths for imports
wip_path = r"d:\CS\CBI\fully_custom_pipeline\WIP"
if wip_path not in sys.path:
    sys.path.insert(0, wip_path)

from paddle_torch.ocr import SimplePaddleOCR
from paddle_torch.config_params import CustomConfig

# Import table recognition utilities
from utils import (
    detect_lines,
    infer_missing_borders,
    find_line_intersections,
    build_table_structure,
    map_ocr_to_cells,
    detect_merged_cells,
    generate_html_table,
)

# ============================================================================
# CONFIGURATION
# ============================================================================

# Input image path (hardcoded)
INPUT_IMAGE = r"D:\CS\CBI\fully_custom_pipeline\images\image_debug55.png"

# Output directory for visualizations
OUTPUT_DIR = r"D:\CS\CBI\fully_custom_pipeline\WIP\table_rec_wire\visualizations"

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Recognition parameters
H_THRESHOLD = 150
H_MIN_LENGTH = 200
V_THRESHOLD = 150
V_MIN_LENGTH = 30
V_MIN_SPACING = 30
V_MIN_LENGTH_THRESHOLD = 25
MERGE_H_MAX_DIFF = 5
MERGE_V_MAX_DIFF = 2
LINE_THRESHOLD = 10
INTERSECTION_TOLERANCE = 10
INFER_BORDERS = True
EDGE_MARGIN = 50

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================


def save_figure(fig, filename, dpi=150):
    """Save a matplotlib figure to the output directory."""
    output_path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    print(f"✓ Saved: {filename}")
    plt.close(fig)


def draw_lines_on_image(img, h_lines, v_lines, title="Lines Detected"):
    """Draw horizontal and vertical lines on image."""
    vis_img = img.copy()

    # Draw horizontal lines in red
    for line in h_lines:
        cv2.line(vis_img, line["start"], line["end"], (0, 0, 255), 2)

    # Draw vertical lines in blue
    for line in v_lines:
        cv2.line(vis_img, line["start"], line["end"], (255, 0, 0), 2)

    fig, ax = plt.subplots(figsize=(15, 10))
    ax.imshow(cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB))
    ax.set_title(
        f"{title}\nHorizontal: {len(h_lines)} (red), Vertical: {len(v_lines)} (blue)",
        fontsize=14,
        fontweight="bold",
    )
    ax.axis("off")
    return fig


def draw_intersections(img, intersections, title="Intersections"):
    """Draw intersection points on image."""
    vis_img = img.copy()

    for intersection in intersections:
        point = intersection["point"]
        cv2.circle(vis_img, (int(point[0]), int(point[1])), 5, (0, 255, 0), -1)

    fig, ax = plt.subplots(figsize=(15, 10))
    ax.imshow(cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB))
    ax.set_title(
        f"{title}\nTotal intersections: {len(intersections)}",
        fontsize=14,
        fontweight="bold",
    )
    ax.axis("off")
    return fig


def draw_table_grid(img, table_cells, title="Table Grid"):
    """Draw the detected table grid structure."""
    vis_img = img.copy()

    # Flatten 2D cell grid
    total_cells = 0
    for row in table_cells:
        for cell_info in row:
            x1, y1 = cell_info["left_x"], cell_info["top_y"]
            x2, y2 = cell_info["right_x"], cell_info["bottom_y"]
            # Draw cell border
            cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            # Add cell row/col label
            label = f"R{cell_info['row']}C{cell_info['col']}"
            cv2.putText(
                vis_img,
                label,
                (x1 + 5, y1 + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 0, 0),
                1,
            )
            total_cells += 1

    fig, ax = plt.subplots(figsize=(15, 10))
    ax.imshow(cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB))
    ax.set_title(f"{title}\nTotal cells: {total_cells}", fontsize=14, fontweight="bold")
    ax.axis("off")
    return fig


def draw_ocr_results(img, ocr_results, title="OCR Results"):
    """Draw OCR bounding boxes and text on image."""
    vis_img = img.copy()

    for i, (box, (text, confidence)) in enumerate(ocr_results):
        # Convert box to integer coordinates
        box = np.array(box, dtype=np.int32)

        # Draw bounding box
        color = (0, 255, 0) if confidence > 0.9 else (0, 165, 255)
        cv2.polylines(vis_img, [box], True, color, 2)

        # Add text number
        cv2.putText(
            vis_img,
            f"{i}",
            (box[0][0], box[0][1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 0),
            2,
        )

    fig, ax = plt.subplots(figsize=(15, 10))
    ax.imshow(cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB))
    ax.set_title(
        f"{title}\nTotal text regions: {len(ocr_results)}",
        fontsize=14,
        fontweight="bold",
    )
    ax.axis("off")
    return fig


def draw_cells_with_text(img, table_cells_with_text, title="Cells with Mapped Text"):
    """Draw table cells with their mapped OCR text."""
    vis_img = img.copy()

    total_cells = 0
    cells_with_text = 0

    # Flatten 2D cell grid
    for row in table_cells_with_text:
        for cell_info in row:
            x1, y1 = cell_info["left_x"], cell_info["top_y"]
            x2, y2 = cell_info["right_x"], cell_info["bottom_y"]
            text = cell_info.get("text", "")

            # Draw cell border
            color = (0, 255, 0) if text else (128, 128, 128)
            thickness = 2 if text else 1
            cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, thickness)

            if text:
                cells_with_text += 1

            # Add cell label with text preview
            if text:
                preview = text[:15] + "..." if len(text) > 15 else text
                label = f"R{cell_info['row']}C{cell_info['col']}: {preview}"
            else:
                label = f"R{cell_info['row']}C{cell_info['col']}"

            # Background for text
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
            cv2.rectangle(
                vis_img, (x1, y1 - th - 4), (x1 + tw + 4, y1), (255, 255, 255), -1
            )
            cv2.putText(
                vis_img,
                label,
                (x1 + 2, y1 - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (0, 0, 0),
                1,
            )
            total_cells += 1

    fig, ax = plt.subplots(figsize=(15, 10))
    ax.imshow(cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB))
    ax.set_title(
        f"{title}\nCells with text: {cells_with_text}/{total_cells}",
        fontsize=14,
        fontweight="bold",
    )
    ax.axis("off")
    return fig


def draw_merged_cells(img, table_cells_with_text, merged_regions, title="Merged Cells"):
    """Draw merged cell regions."""
    vis_img = img.copy()

    # Draw all cells
    for row in table_cells_with_text:
        for cell_info in row:
            x1, y1 = cell_info["left_x"], cell_info["top_y"]
            x2, y2 = cell_info["right_x"], cell_info["bottom_y"]
            cv2.rectangle(vis_img, (x1, y1), (x2, y2), (200, 200, 200), 1)

    # Highlight merged cells
    colors = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
        (255, 0, 255),
        (0, 255, 255),
    ]

    for i, region in enumerate(merged_regions):
        color = colors[i % len(colors)]

        # Get bounding box from start and end cells
        start_cell = table_cells_with_text[region["start_row"]][region["start_col"]]
        end_cell = table_cells_with_text[region["end_row"]][region["end_col"]]

        x1 = start_cell["left_x"]
        y1 = start_cell["top_y"]
        x2 = end_cell["right_x"]
        y2 = end_cell["bottom_y"]

        # Draw merged region border
        cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, 3)

        # Add label
        label = f"Merged ({region['rowspan']}x{region['colspan']})"
        cv2.putText(
            vis_img, label, (x1 + 5, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
        )

    fig, ax = plt.subplots(figsize=(15, 10))
    ax.imshow(cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB))
    ax.set_title(
        f"{title}\nMerged regions: {len(merged_regions)}",
        fontsize=14,
        fontweight="bold",
    )
    ax.axis("off")
    return fig


# ============================================================================
# MAIN PIPELINE
# ============================================================================


def main():
    print("=" * 80)
    print("TABLE RECOGNITION PIPELINE VISUALIZATION")
    print("=" * 80)
    print(f"Input image: {INPUT_IMAGE}")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 80)

    # Step 0: Load image
    print("\n[Step 0] Loading image...")
    img = cv2.imread(INPUT_IMAGE)
    if img is None:
        print(f"❌ Error: Could not load image from {INPUT_IMAGE}")
        return

    print(f"✓ Image loaded: {img.shape}")

    # Save original image
    fig, ax = plt.subplots(figsize=(15, 10))
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax.set_title(
        f"Original Image\nSize: {img.shape[1]}x{img.shape[0]}",
        fontsize=14,
        fontweight="bold",
    )
    ax.axis("off")
    save_figure(fig, "01_original_image.png")

    # Step 1: Convert to grayscale
    print("\n[Step 1] Converting to grayscale...")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    fig, ax = plt.subplots(figsize=(15, 10))
    ax.imshow(gray, cmap="gray")
    ax.set_title("Grayscale Image", fontsize=14, fontweight="bold")
    ax.axis("off")
    save_figure(fig, "02_grayscale.png")

    # Step 2: Morphological line detection preprocessing
    print("\n[Step 2] Applying morphological preprocessing...")
    # Invert the image (lines become bright)
    gray_inv = cv2.bitwise_not(gray)

    # Apply adaptive thresholding
    binary = cv2.adaptiveThreshold(
        gray_inv, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, -2
    )

    # Detect horizontal lines using morphology
    rows, cols = binary.shape
    horizontal_size = max(1, int(cols / 20))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horizontal_size, 1))
    detected_horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)

    # Detect vertical lines using morphology
    vertical_size = max(1, int(rows / 20))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vertical_size))
    detected_vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)

    # Combine horizontal and vertical
    detected_lines_combined = cv2.addWeighted(
        detected_horizontal, 1, detected_vertical, 1, 0
    )

    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("Morphological Line Detection", fontsize=16, fontweight="bold")

    axes[0, 0].imshow(binary, cmap="gray")
    axes[0, 0].set_title("Binary Image (Inverted & Thresholded)")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(detected_horizontal, cmap="gray")
    axes[0, 1].set_title("Horizontal Lines (Morphological)")
    axes[0, 1].axis("off")

    axes[1, 0].imshow(detected_vertical, cmap="gray")
    axes[1, 0].set_title("Vertical Lines (Morphological)")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(detected_lines_combined, cmap="gray")
    axes[1, 1].set_title("Combined Lines")
    axes[1, 1].axis("off")

    save_figure(fig, "03_morphological_line_detection.png")
    print("✓ Morphological detection complete")

    # Step 3: Initialize and run OCR
    print("\n[Step 3] Running OCR...")
    try:
        ocr = SimplePaddleOCR(
            det_model_path="../paddle_torch/models/Multilingual_PP-OCRv3_det_infer.pth",
            rec_model_path="../paddle_torch/models/en_PP-OCRv5_rec_infer.pth",
            char_dict_path="../paddle_torch/dicts/ppocrv5_en_dict.txt",
            config_path="../paddle_torch/config.yaml",
            device="cpu",
            quality_config=CustomConfig,
        )
        ocr_results = ocr.ocr(img, det=True, rec=True)
        print(f"✓ OCR completed: {len(ocr_results)} text regions detected")

        # Print OCR results
        print("\nOCR Text Detected:")
        for i, (box, (text, confidence)) in enumerate(ocr_results):
            print(f"  [{i}] '{text}' (conf: {confidence:.3f})")

        # Visualize OCR results
        fig = draw_ocr_results(img, ocr_results, "OCR Results")
        save_figure(fig, "04_ocr_results.png")

    except Exception as e:
        print(f"❌ Error running OCR: {e}")
        return

    # Step 4: Detect lines
    print("\n[Step 4] Detecting horizontal and vertical lines...")
    horizontal_lines, vertical_lines = detect_lines(
        gray,
        h_threshold=H_THRESHOLD,
        h_min_length=H_MIN_LENGTH,
        v_threshold=V_THRESHOLD,
        v_min_length=V_MIN_LENGTH,
        v_min_spacing=V_MIN_SPACING,
        v_min_length_threshold=V_MIN_LENGTH_THRESHOLD,
        merge_h_max_diff=MERGE_H_MAX_DIFF,
        merge_v_max_diff=MERGE_V_MAX_DIFF,
    )
    print(f"✓ Detected {len(horizontal_lines)} horizontal lines")
    print(f"✓ Detected {len(vertical_lines)} vertical lines")

    fig = draw_lines_on_image(
        img, horizontal_lines, vertical_lines, "Initial Line Detection"
    )
    save_figure(fig, "05_initial_lines.png")

    # Step 5: Infer missing borders
    if INFER_BORDERS:
        print("\n[Step 5] Inferring missing table borders...")
        horizontal_lines_before = len(horizontal_lines)
        vertical_lines_before = len(vertical_lines)

        horizontal_lines, vertical_lines = infer_missing_borders(
            gray,
            horizontal_lines,
            vertical_lines,
            ocr_results,
            edge_margin=EDGE_MARGIN,
        )

        h_added = len(horizontal_lines) - horizontal_lines_before
        v_added = len(vertical_lines) - vertical_lines_before
        print(f"✓ Added {h_added} horizontal borders, {v_added} vertical borders")

        fig = draw_lines_on_image(
            img, horizontal_lines, vertical_lines, "Lines After Border Inference"
        )
        save_figure(fig, "06_lines_with_inferred_borders.png")

    # Step 6: Find intersections
    print("\n[Step 6] Finding line intersections...")
    intersections = find_line_intersections(
        horizontal_lines, vertical_lines, tolerance=INTERSECTION_TOLERANCE
    )
    print(f"✓ Found {len(intersections)} intersection points")

    fig = draw_intersections(img, intersections, "Line Intersections")
    save_figure(fig, "07_intersections.png")

    # Step 7: Build table structure
    print("\n[Step 7] Building table structure...")
    table_cells, sorted_h_lines, sorted_v_lines = build_table_structure(
        horizontal_lines, vertical_lines, intersections
    )
    # Count total cells (table_cells is a 2D list)
    total_cells = sum(len(row) for row in table_cells)
    print(f"✓ Built table with {total_cells} cells ({len(table_cells)} rows)")

    fig = draw_table_grid(img, table_cells, "Table Grid Structure")
    save_figure(fig, "08_table_grid.png")

    # Step 8: Map OCR to cells
    print("\n[Step 8] Mapping OCR text to cells...")
    table_cells_with_text = map_ocr_to_cells(
        ocr_results, table_cells, line_threshold=LINE_THRESHOLD
    )
    # Count cells with text
    cells_with_text = sum(
        1 for row in table_cells_with_text for c in row if c.get("text")
    )
    print(f"✓ Mapped text to {cells_with_text} cells")

    fig = draw_cells_with_text(img, table_cells_with_text, "Cells with Mapped Text")
    save_figure(fig, "09_cells_with_text.png")

    # Step 9: Detect merged cells
    print("\n[Step 9] Detecting merged cells...")
    merged_regions = detect_merged_cells(
        table_cells_with_text, horizontal_lines, vertical_lines, intersections
    )
    print(f"✓ Detected {len(merged_regions)} merged regions")

    if merged_regions:
        for i, region in enumerate(merged_regions):
            print(
                f"  Merged region {i+1}: {region['rowspan']}x{region['colspan']} "
                f"at row {region['start_row']}, col {region['start_col']}"
            )

    fig = draw_merged_cells(img, table_cells_with_text, merged_regions, "Merged Cells")
    save_figure(fig, "10_merged_cells.png")

    # Step 10: Generate HTML
    print("\n[Step 10] Generating HTML table...")
    html_output = generate_html_table(table_cells_with_text, merged_regions)

    # Calculate total cells
    total_cells = sum(len(row) for row in table_cells_with_text)

    # Save HTML to file
    html_path = os.path.join(OUTPUT_DIR, "11_table_output.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(
            """<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Table Recognition Output</title>
    <style>
        body { font-family: Arial, sans-serif; padding: 20px; }
        table { border-collapse: collapse; margin: 20px 0; }
        td, th { border: 1px solid #000; padding: 8px; }
        .info { background-color: #f0f0f0; padding: 10px; margin: 10px 0; }
    </style>
</head>
<body>
    <h1>Table Recognition Output</h1>
    <div class="info">
        <strong>Input Image:</strong> """
            + INPUT_IMAGE
            + """<br>
        <strong>Cells:</strong> """
            + str(total_cells)
            + """<br>
        <strong>Merged Regions:</strong> """
            + str(len(merged_regions))
            + """
    </div>
"""
            + html_output
            + """
</body>
</html>"""
        )

    print(f"✓ Saved: 11_table_output.html")

    # Create summary visualization
    print("\n[Step 11] Creating summary visualization...")
    fig, axes = plt.subplots(2, 3, figsize=(20, 13))
    fig.suptitle("Table Recognition Pipeline Summary", fontsize=16, fontweight="bold")

    # Original
    axes[0, 0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("1. Original Image")
    axes[0, 0].axis("off")

    # OCR Results
    vis_img_ocr = img.copy()
    for box, _ in ocr_results:
        box = np.array(box, dtype=np.int32)
        cv2.polylines(vis_img_ocr, [box], True, (0, 255, 0), 2)
    axes[0, 1].imshow(cv2.cvtColor(vis_img_ocr, cv2.COLOR_BGR2RGB))
    axes[0, 1].set_title(f"2. OCR Results ({len(ocr_results)} regions)")
    axes[0, 1].axis("off")

    # Lines
    vis_img_lines = img.copy()
    for line in horizontal_lines:
        cv2.line(vis_img_lines, line["start"], line["end"], (0, 0, 255), 2)
    for line in vertical_lines:
        cv2.line(vis_img_lines, line["start"], line["end"], (255, 0, 0), 2)
    axes[0, 2].imshow(cv2.cvtColor(vis_img_lines, cv2.COLOR_BGR2RGB))
    axes[0, 2].set_title(
        f"3. Lines (H:{len(horizontal_lines)}, V:{len(vertical_lines)})"
    )
    axes[0, 2].axis("off")

    # Intersections
    vis_img_int = img.copy()
    for intersection in intersections:
        point = intersection["point"]
        cv2.circle(vis_img_int, (int(point[0]), int(point[1])), 5, (0, 255, 0), -1)
    axes[1, 0].imshow(cv2.cvtColor(vis_img_int, cv2.COLOR_BGR2RGB))
    axes[1, 0].set_title(f"4. Intersections ({len(intersections)})")
    axes[1, 0].axis("off")

    # Table Grid
    vis_img_grid = img.copy()
    for row in table_cells:
        for cell_info in row:
            x1, y1 = cell_info["left_x"], cell_info["top_y"]
            x2, y2 = cell_info["right_x"], cell_info["bottom_y"]
            cv2.rectangle(vis_img_grid, (x1, y1), (x2, y2), (0, 255, 0), 2)
    axes[1, 1].imshow(cv2.cvtColor(vis_img_grid, cv2.COLOR_BGR2RGB))
    axes[1, 1].set_title(f"5. Table Grid ({total_cells} cells)")
    axes[1, 1].axis("off")

    # Final with text
    vis_img_final = img.copy()
    for row in table_cells_with_text:
        for cell_info in row:
            x1, y1 = cell_info["left_x"], cell_info["top_y"]
            x2, y2 = cell_info["right_x"], cell_info["bottom_y"]
            color = (0, 255, 0) if cell_info.get("text") else (128, 128, 128)
            cv2.rectangle(vis_img_final, (x1, y1), (x2, y2), color, 2)
    axes[1, 2].imshow(cv2.cvtColor(vis_img_final, cv2.COLOR_BGR2RGB))
    axes[1, 2].set_title(f"6. Final ({cells_with_text} with text)")
    axes[1, 2].axis("off")

    save_figure(fig, "12_summary.png", dpi=200)

    print("\n" + "=" * 80)
    print("✓ PIPELINE COMPLETE!")
    print("=" * 80)
    print(f"\nAll visualizations saved to: {OUTPUT_DIR}")
    print("\nGenerated files:")
    print("  01_original_image.png")
    print("  02_grayscale.png")
    print("  03_morphological_line_detection.png")
    print("  04_ocr_results.png")
    print("  05_initial_lines.png")
    print("  06_lines_with_inferred_borders.png")
    print("  07_intersections.png")
    print("  08_table_grid.png")
    print("  09_cells_with_text.png")
    print("  10_merged_cells.png")
    print("  11_table_output.html")
    print("  12_summary.png")
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
