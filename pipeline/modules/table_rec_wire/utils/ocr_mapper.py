"""OCR to cell mapping utilities for wired table recognition."""

import numpy as np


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

    Returns:
        Updated table_cells with text and confidence values
    """
    # Sort OCR results in proper reading order
    sorted_ocr_results = sort_ocr_regions_reading_order(ocr_results, line_threshold)

    # Flatten cell grid for easier processing
    all_cells = []
    for row in table_cells:
        all_cells.extend(row)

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
