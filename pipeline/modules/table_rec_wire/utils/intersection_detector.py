"""Intersection detection utilities for wired table recognition."""


def find_line_intersections(horizontal_lines, vertical_lines, tolerance=10):
    """
    Find intersection points between horizontal and vertical lines with fuzzy tolerance.
    This allows for more robust detection when lines don't perfectly align.

    Args:
        horizontal_lines: List of horizontal line dictionaries
        vertical_lines: List of vertical line dictionaries
        tolerance: Maximum pixel distance to consider as an intersection (default: 10)

    Returns:
        List of intersection dictionaries with point, line indices, and coordinates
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

            # Fuzzy check: Allow tolerance for imperfect alignment
            # Check if vertical line x is within horizontal line span (with tolerance)
            h_intersects = h_x_start - tolerance <= v_x <= h_x_end + tolerance

            # Check if horizontal line y is within vertical line span (with tolerance)
            v_intersects = v_y_start - tolerance <= h_y <= v_y_end + tolerance

            if h_intersects and v_intersects:
                intersection = {
                    "point": (v_x, h_y),
                    "horizontal_line_idx": h_idx,
                    "vertical_line_idx": v_idx,
                    "horizontal_y": h_y,
                    "vertical_x": v_x,
                }
                intersections.append(intersection)

    return intersections
