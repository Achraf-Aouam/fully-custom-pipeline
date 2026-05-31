"""Line detection utilities for wired table recognition."""

import cv2
import numpy as np


def detect_horizontal_lines_morph(binary_img, min_length_ratio=20):
    """
    Detect horizontal lines using morphological operations.

    Args:
        binary_img: Binary image (inverted, lines are bright)
        min_length_ratio: Ratio of image width to define minimum line length (1/scale)

    Returns:
        List of horizontal line dictionaries
    """
    rows, cols = binary_img.shape
    horizontal_size = max(1, int(cols / min_length_ratio))

    # Create kernel for horizontal lines
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horizontal_size, 1))

    # Morphological opening to isolate horizontal lines
    detected_lines = cv2.morphologyEx(binary_img, cv2.MORPH_OPEN, h_kernel)

    # Find contours
    contours, _ = cv2.findContours(
        detected_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    horizontal_lines = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        # Filter noise: Must be significantly wider than tall
        # Using a fixed small threshold like in the prototype or relative
        if w > 50:  # Threshold from prototype
            center_y = y + h // 2
            horizontal_lines.append(
                {
                    "start": (x, center_y),
                    "end": (x + w, center_y),
                    "length": w,
                    "y": center_y,
                }
            )

    return horizontal_lines


def detect_vertical_lines_morph(binary_img, min_length_ratio=20):
    """
    Detect vertical lines using morphological operations.

    Args:
        binary_img: Binary image (inverted, lines are bright)
        min_length_ratio: Ratio of image height to define minimum line length (1/scale)

    Returns:
        List of vertical line dictionaries
    """
    rows, cols = binary_img.shape
    vertical_size = max(1, int(rows / min_length_ratio))

    # Create kernel for vertical lines
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vertical_size))

    # Morphological opening to isolate vertical lines
    detected_lines = cv2.morphologyEx(binary_img, cv2.MORPH_OPEN, v_kernel)

    # Find contours
    contours, _ = cv2.findContours(
        detected_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    vertical_lines = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        # Filter noise: Must be significantly taller than wide
        if h > 20:  # Threshold from prototype
            center_x = x + w // 2
            vertical_lines.append(
                {
                    "start": (center_x, y),
                    "end": (center_x, y + h),
                    "length": h,
                    "x": center_x,
                }
            )

    return vertical_lines


def filter_floating_vertical_lines(v_lines, h_lines, tolerance=10):
    """
    Removes vertical lines that do not connect to any horizontal line.
    
    Args:
        v_lines: List of vertical line dictionaries
        h_lines: List of horizontal line dictionaries
        tolerance: Tolerance in pixels for connection check
        
    Returns:
        Filtered list of vertical line dictionaries
    """
    valid_v_lines = []

    for v in v_lines:
        # 1. Trust long lines automatically (Main table borders)
        if v["length"] > 100:
            valid_v_lines.append(v)
            continue

        # 2. For short lines, check for intersections
        v_x = v["x"]
        v_top = v["start"][1]
        v_bottom = v["end"][1]

        has_connection = False

        for h in h_lines:
            h_y = h["y"]
            h_start_x = h["start"][0]
            h_end_x = h["end"][0]

            # Check if Vertical line is within the X-range of the Horizontal line
            if (h_start_x - tolerance) <= v_x <= (h_end_x + tolerance):

                # Check Top Connection
                if abs(v_top - h_y) <= tolerance:
                    has_connection = True
                    break

                # Check Bottom Connection
                if abs(v_bottom - h_y) <= tolerance:
                    has_connection = True
                    break

                # Check Crossing
                if v_top < h_y and v_bottom > h_y:
                    has_connection = True
                    break

        if has_connection:
            valid_v_lines.append(v)

    return valid_v_lines


def merge_nearby_horizontal_lines(horizontal_lines, max_row_diff=1):
    """
    Merge horizontal lines that are within max_row_diff rows of each other.

    Args:
        horizontal_lines: List of horizontal line dictionaries
        max_row_diff: Maximum row difference for merging

    Returns:
        List of merged horizontal lines
    """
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
    """
    Merge vertical lines that are within max_col_diff columns of each other.

    Args:
        vertical_lines: List of vertical line dictionaries
        max_col_diff: Maximum column difference for merging

    Returns:
        List of merged vertical lines
    """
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


def detect_lines(
    gray_img,
    h_threshold=100,  # Kept for signature compatibility but used as dummy or adaption if needed
    h_min_length=200, # Kept for signature compatibility
    v_threshold=100,  # Kept
    v_min_length=15,  # Kept
    v_min_spacing=30, # Kept
    v_min_length_threshold=25, # Kept
    merge_h_max_diff=1,
    merge_v_max_diff=1,
):
    """
    Detect and merge horizontal and vertical lines in a grayscale image using morphological operations.
    
    Args:
        gray_img: Grayscale image array
        h_threshold: (Unused in morph mode, kept for compatibility)
        h_min_length: (Unused in morph mode, kept for compatibility)
        v_threshold: (Unused in morph mode, kept for compatibility)
        v_min_length: (Unused in morph mode, kept for compatibility)
        v_min_spacing: (Unused in morph mode, kept for compatibility)
        v_min_length_threshold: (Unused in morph mode, kept for compatibility)
        merge_h_max_diff: Maximum row difference for merging horizontal lines
        merge_v_max_diff: Maximum column difference for merging vertical lines

    Returns:
        Tuple of (merged_horizontal_lines, merged_vertical_lines)
    """
    # 1. Preprocess: Adaptive Thresholding
    # Invert the image (Text/Lines become bright, background becomes dark)
    gray_inv = cv2.bitwise_not(gray_img)

    # Apply Adaptive Thresholding
    binary = cv2.adaptiveThreshold(
        gray_inv, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, -2
    )

    # 2. Detect Lines (Morphological)
    # The 'scale' parameter from prototype was 20. 
    # We can stick to that or expose it. Hardcoding to 20 as in prototype for now.
    horizontal_lines = detect_horizontal_lines_morph(binary, min_length_ratio=20)
    vertical_lines = detect_vertical_lines_morph(binary, min_length_ratio=20)

    # 3. Merge nearby lines
    merged_horizontal = merge_nearby_horizontal_lines(
        horizontal_lines, max_row_diff=10 # Increased default as per prototype
    )
    merged_vertical = merge_nearby_vertical_lines(
        vertical_lines, max_col_diff=5 # Increased default as per prototype
    )

    # 4. Filter Floating Vertical Lines
    # This replaces the old filter_vertical_lines which was noise based.
    # Now we filter based on connectivity to horizontal structure.
    merged_vertical = filter_floating_vertical_lines(
        merged_vertical, merged_horizontal, tolerance=15
    )

    return merged_horizontal, merged_vertical


def merge_nearby_lines(horizontal_lines, vertical_lines, max_h_diff=1, max_v_diff=1):
    """
    Merge nearby horizontal and vertical lines.

    Args:
        horizontal_lines: List of horizontal line dictionaries
        vertical_lines: List of vertical line dictionaries
        max_h_diff: Maximum row difference for merging horizontal lines
        max_v_diff: Maximum column difference for merging vertical lines

    Returns:
        Tuple of (merged_horizontal_lines, merged_vertical_lines)
    """
    merged_horizontal = merge_nearby_horizontal_lines(horizontal_lines, max_h_diff)
    merged_vertical = merge_nearby_vertical_lines(vertical_lines, max_v_diff)

    return merged_horizontal, merged_vertical


def infer_missing_borders(
    img, horizontal_lines, vertical_lines, ocr_results, edge_margin=50
):
    """
    Infer missing table borders by analyzing OCR bounding boxes and image dimensions.
    This helps handle tables where edge borders may be missing or faint.

    Args:
        img: Original image (grayscale or BGR)
        horizontal_lines: List of horizontal line dictionaries
        vertical_lines: List of vertical line dictionaries
        ocr_results: List of (box, (text, confidence)) tuples from OCR
        edge_margin: Margin (in pixels) from image edge to consider as border

    Returns:
        Tuple of (complete_horizontal_lines, complete_vertical_lines) with inferred borders
    """
    # Get image dimensions
    if len(img.shape) == 3:
        height, width = img.shape[:2]
    else:
        height, width = img.shape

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
    # print(f"  Left border check: has_left_border={has_left_border}")
    if not has_left_border:
        border_x = max(0, leftmost_content - 10)
        # print(f"  ✅ ADDING LEFT BORDER at x={border_x} (spanning full height)")
        updated_v_lines.append(
            {
                "start": (border_x, 0),
                "end": (border_x, height),
                "length": height,
                "x": border_x,
                "inferred": True,
            }
        )
    # else:
    #     print(f"  ❌ Left border already exists")

    # Check for missing right border
    has_right_border = any(line["x"] > width - edge_margin for line in vertical_lines)
    # print(f"  Right border check: has_right_border={has_right_border}")
    if not has_right_border:
        border_x = min(width, rightmost_content + 10)
        # print(f"  ✅ ADDING RIGHT BORDER at x={border_x} (spanning full height)")
        updated_v_lines.append(
            {
                "start": (border_x, 0),
                "end": (border_x, height),
                "length": height,
                "x": border_x,
                "inferred": True,
            }
        )
    # else:
    #     print(f"  ❌ Right border already exists")

    # Check for missing top border
    has_top_border = any(line["y"] < edge_margin for line in horizontal_lines)
    # print(f"  Top border check: has_top_border={has_top_border}")
    if not has_top_border:
        border_y = max(0, topmost_content - 10)
        # print(f"  ✅ ADDING TOP BORDER at y={border_y} (spanning full width)")
        updated_h_lines.append(
            {
                "start": (0, border_y),
                "end": (width, border_y),
                "length": width,
                "y": border_y,
                "inferred": True,
            }
        )
    # else:
    #     print(f"  ❌ Top border already exists")

    # Check for missing bottom border
    has_bottom_border = any(
        line["y"] > height - edge_margin for line in horizontal_lines
    )
    # print(f"  Bottom border check: has_bottom_border={has_bottom_border}")
    if not has_bottom_border:
        border_y = min(height, bottommost_content + 10)
        # print(f"  ✅ ADDING BOTTOM BORDER at y={border_y} (spanning full width)")
        updated_h_lines.append(
            {
                "start": (0, border_y),
                "end": (width, border_y),
                "length": width,
                "y": border_y,
                "inferred": True,
            }
        )
    # else:
    #     print(f"  ❌ Bottom border already exists")

    # print(
    #     f"  Final line counts: {len(updated_h_lines)} horizontal, {len(updated_v_lines)} vertical"
    # )

    return updated_h_lines, updated_v_lines
