"""Table structure building utilities for wired table recognition."""


def build_table_structure(horizontal_lines, vertical_lines, intersections):
    """
    Build a table grid structure from line intersections.

    Args:
        horizontal_lines: List of horizontal line dictionaries
        vertical_lines: List of vertical line dictionaries
        intersections: List of intersection dictionaries

    Returns:
        Tuple of (cells, sorted_h_lines, sorted_v_lines) where cells is a 2D list of cell dictionaries
    """
    # Sort horizontal lines by y coordinate (top to bottom)
    sorted_h_lines = sorted(horizontal_lines, key=lambda l: l["y"])
    # Sort vertical lines by x coordinate (left to right)
    sorted_v_lines = sorted(vertical_lines, key=lambda l: l["x"])

    # Build grid of cells (defined by corner intersections)
    # A cell exists between row i and row i+1, and col j and col j+1
    num_rows = len(sorted_h_lines) - 1  # Cells between lines
    num_cols = len(sorted_v_lines) - 1  # Cells between lines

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
