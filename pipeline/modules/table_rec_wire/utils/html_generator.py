"""HTML generation utilities for wired table recognition."""


def generate_html_table(table_cells, merged_regions):
    """
    Generate clean HTML table without styling.

    Args:
        table_cells: 2D list of cell dictionaries
        merged_regions: List of merged region dictionaries

    Returns:
        String containing raw HTML table markup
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
    html.append("<table>")

    # Generate table rows
    for row_idx in range(num_rows):
        html.append("  <tr>")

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

                    # Determine cell tag (th for first row, td otherwise)
                    tag = "th" if row_idx == 0 else "td"

                    # Build cell HTML
                    attrs = []
                    if rowspan > 1:
                        attrs.append(f'rowspan="{rowspan}"')
                    if colspan > 1:
                        attrs.append(f'colspan="{colspan}"')

                    attr_str = " " + " ".join(attrs) if attrs else ""
                    html.append(f"    <{tag}{attr_str}>{text}</{tag}>")
            else:
                # Regular cell (not merged)
                text = cell["text"]

                # Determine cell tag
                tag = "th" if row_idx == 0 else "td"

                html.append(f"    <{tag}>{text}</{tag}>")

        html.append("  </tr>")

    html.append("</table>")

    return "\n".join(html)
