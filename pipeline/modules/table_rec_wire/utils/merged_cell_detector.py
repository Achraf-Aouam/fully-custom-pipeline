"""Merged cell detection utilities for wired table recognition."""

import numpy as np


def detect_merged_cells(table_cells, horizontal_lines, vertical_lines, intersections):
    """
    Detect merged cells by analyzing missing grid lines.
    A merged cell spans multiple grid positions.

    Args:
        table_cells: 2D list of cell dictionaries
        horizontal_lines: List of horizontal line dictionaries
        vertical_lines: List of vertical line dictionaries
        intersections: List of intersection dictionaries

    Returns:
        List of merged region dictionaries with start/end positions, rowspan/colspan, and text
    """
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
            else:
                processed_cells.add(cell_id)

    return merged_regions
