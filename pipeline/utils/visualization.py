"""
Visualization Utilities

Provides visualization functions for pipeline outputs.
"""

from typing import Union, List, Dict, Tuple, Optional, Any
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2


# Color palette for different classes
CLASS_COLORS = {
    0: (255, 0, 0),  # title - red
    1: (0, 255, 0),  # plain text - green
    2: (128, 128, 128),  # abandon - gray
    3: (255, 165, 0),  # figure - orange
    4: (255, 192, 203),  # figure_caption - pink
    5: (0, 0, 255),  # table - blue
    6: (0, 191, 255),  # table_caption - deep sky blue
    7: (135, 206, 250),  # table_footnote - light sky blue
    8: (255, 255, 0),  # isolate_formula - yellow
    9: (255, 215, 0),  # formula_caption - gold
}

CLASS_NAMES = {
    0: "title",
    1: "text",
    2: "abandon",
    3: "figure",
    4: "fig_cap",
    5: "table",
    6: "tbl_cap",
    7: "tbl_foot",
    8: "formula",
    9: "for_cap",
}

# Map string class names to IDs
CLASS_NAME_TO_ID = {
    "title": 0,
    "plain text": 1,
    "text": 1,
    "abandon": 2,
    "figure": 3,
    "figure_caption": 4,
    "fig_cap": 4,
    "table": 5,
    "table_caption": 6,
    "tbl_cap": 6,
    "table_footnote": 7,
    "tbl_foot": 7,
    "isolate_formula": 8,
    "formula": 8,
    "formula_caption": 9,
    "for_cap": 9,
}


def visualize_layout(
    image: Union[np.ndarray, Image.Image],
    boxes: List[Dict[str, Any]],
    show_labels: bool = True,
    show_confidence: bool = False,
    line_width: int = 2,
    font_size: int = 12,
) -> Image.Image:
    """
    Visualize layout detection results.

    Args:
        image: Input image
        boxes: List of detection boxes with keys:
               - 'bbox': [x1, y1, x2, y2]
               - 'class': class ID
               - 'confidence': confidence score (optional)
               - 'label': text label (optional)
        show_labels: Whether to show class labels
        show_confidence: Whether to show confidence scores
        line_width: Border line width
        font_size: Label font size

    Returns:
        Annotated PIL Image
    """
    # Convert to PIL
    if isinstance(image, np.ndarray):
        if len(image.shape) == 2:
            img = Image.fromarray(image).convert("RGB")
        else:
            img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    else:
        img = image.copy()

    draw = ImageDraw.Draw(img)

    # Try to load font
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except:
        font = ImageFont.load_default()

    # Draw each box
    for box_info in boxes:
        bbox = box_info.get("bbox", box_info.get("box"))
        if bbox is None:
            continue  # Skip if no bbox

        class_field = box_info.get("class", box_info.get("class_id", 1))

        # Convert string class names to IDs
        if isinstance(class_field, str):
            class_id = CLASS_NAME_TO_ID.get(class_field.lower(), 1)
            label = class_field
        else:
            class_id = class_field
            label = box_info.get("label", CLASS_NAMES.get(class_id, "unknown"))

        conf = box_info.get("confidence", box_info.get("conf", 1.0))

        # Get color
        color = CLASS_COLORS.get(class_id, (255, 255, 255))

        # Draw rectangle
        x1, y1, x2, y2 = bbox
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)

        # Draw label
        if show_labels:
            text = label
            if show_confidence:
                text += f" {conf:.2f}"

            # Get text size for background
            try:
                bbox_text = draw.textbbox((x1, y1), text, font=font)
                text_width = bbox_text[2] - bbox_text[0]
                text_height = bbox_text[3] - bbox_text[1]
            except:
                text_width = len(text) * font_size // 2
                text_height = font_size

            # Draw background
            draw.rectangle(
                [x1, y1 - text_height - 4, x1 + text_width + 4, y1], fill=color
            )

            # Draw text
            draw.text(
                (x1 + 2, y1 - text_height - 2), text, fill=(255, 255, 255), font=font
            )

    return img


def visualize_ocr_results(
    image: Union[np.ndarray, Image.Image],
    ocr_results: List[Tuple[List, Tuple[str, float]]],
    show_text: bool = True,
    show_confidence: bool = False,
    line_width: int = 2,
    font_size: int = 10,
) -> Image.Image:
    """
    Visualize OCR detection and recognition results.

    Args:
        image: Input image
        ocr_results: List of (box, (text, confidence)) tuples
        show_text: Whether to show recognized text
        show_confidence: Whether to show confidence scores
        line_width: Border line width
        font_size: Text font size

    Returns:
        Annotated PIL Image
    """
    # Convert to PIL
    if isinstance(image, np.ndarray):
        if len(image.shape) == 2:
            img = Image.fromarray(image).convert("RGB")
        else:
            img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    else:
        img = image.copy()

    draw = ImageDraw.Draw(img)

    # Try to load font
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except:
        font = ImageFont.load_default()

    # Draw each OCR result
    for box, (text, conf) in ocr_results:
        # Convert box to polygon
        if isinstance(box, np.ndarray):
            box = box.tolist()

        # Draw polygon
        points = [(int(pt[0]), int(pt[1])) for pt in box]
        draw.polygon(points, outline=(0, 255, 0), width=line_width)

        # Draw text label
        if show_text and text:
            label = text[:20]  # Limit length
            if show_confidence:
                label += f" ({conf:.2f})"

            # Position at top-left of box
            x, y = int(box[0][0]), int(box[0][1])

            # Draw with background
            try:
                bbox_text = draw.textbbox((x, y - font_size - 4), label, font=font)
                draw.rectangle(
                    [
                        bbox_text[0] - 2,
                        bbox_text[1] - 2,
                        bbox_text[2] + 2,
                        bbox_text[3] + 2,
                    ],
                    fill=(0, 255, 0),
                )
            except:
                pass

            draw.text((x, y - font_size - 4), label, fill=(255, 255, 255), font=font)

    return img


def visualize_table_structure(
    image: Union[np.ndarray, Image.Image],
    cells: Optional[List[List[int]]] = None,
    rows: Optional[List] = None,
    cols: Optional[List] = None,
    line_width: int = 2,
) -> Image.Image:
    """
    Visualize detected table structure.

    Args:
        image: Table image
        cells: List of cell bounding boxes [x1, y1, x2, y2]
        rows: Row positions
        cols: Column positions
        line_width: Line width

    Returns:
        Annotated PIL Image
    """
    # Convert to PIL
    if isinstance(image, np.ndarray):
        if len(image.shape) == 2:
            img = Image.fromarray(image).convert("RGB")
        else:
            img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    else:
        img = image.copy()

    draw = ImageDraw.Draw(img)

    # Draw cells
    if cells:
        for cell in cells:
            if len(cell) >= 4:
                x1, y1, x2, y2 = cell[:4]
                draw.rectangle([x1, y1, x2, y2], outline=(0, 0, 255), width=line_width)

    # Draw row lines
    if rows:
        width = img.width
        for y in rows:
            draw.line([(0, y), (width, y)], fill=(255, 0, 0), width=line_width)

    # Draw column lines
    if cols:
        height = img.height
        for x in cols:
            draw.line([(x, 0), (x, height)], fill=(0, 255, 0), width=line_width)

    return img


def visualize_reading_order(
    image: Union[np.ndarray, Image.Image],
    boxes: List[Dict[str, Any]],
    line_width: int = 2,
    font_size: int = 20,
) -> Image.Image:
    """
    Visualize reading order with sequence numbers.

    Args:
        image: Input image
        boxes: List of boxes with 'bbox', 'sequence', and optionally 'class'
        line_width: Border line width
        font_size: Number font size

    Returns:
        Annotated PIL Image
    """
    # Convert to PIL
    if isinstance(image, np.ndarray):
        if len(image.shape) == 2:
            img = Image.fromarray(image).convert("RGB")
        else:
            img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    else:
        img = image.copy()

    draw = ImageDraw.Draw(img)

    # Try to load font
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except:
        font = ImageFont.load_default()

    # Draw boxes with sequence numbers
    for box_info in boxes:
        bbox = box_info.get("bbox", box_info.get("box"))
        if bbox is None:
            continue  # Skip if no bbox

        sequence = box_info.get("sequence", box_info.get("reading_order", 0))
        class_id = box_info.get("class", box_info.get("class_id", 1))

        # Convert string class names to IDs if needed
        if isinstance(class_id, str):
            class_id = CLASS_NAME_TO_ID.get(class_id.lower(), 1)

        # Get color
        color = CLASS_COLORS.get(class_id, (255, 255, 255))

        # Draw rectangle
        x1, y1, x2, y2 = bbox
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)

        # Draw sequence number in center
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2

        text = str(sequence)

        # Draw circle background
        radius = font_size + 5
        draw.ellipse(
            [
                center_x - radius,
                center_y - radius,
                center_x + radius,
                center_y + radius,
            ],
            fill=(255, 0, 0),
            outline=(255, 255, 255),
            width=2,
        )

        # Draw text
        try:
            bbox_text = draw.textbbox(
                (center_x, center_y), text, font=font, anchor="mm"
            )
            draw.text(
                (center_x, center_y), text, fill=(255, 255, 255), font=font, anchor="mm"
            )
        except:
            draw.text(
                (center_x - len(text) * font_size // 4, center_y - font_size // 2),
                text,
                fill=(255, 255, 255),
                font=font,
            )

    return img


def save_visualization(
    image: Image.Image, output_path: Union[str, Path], create_dirs: bool = True
) -> Path:
    """
    Save visualization image to file.

    Args:
        image: PIL Image to save
        output_path: Output file path
        create_dirs: Whether to create parent directories

    Returns:
        Path where image was saved
    """
    from .io_utils import ensure_dir

    output_path = Path(output_path)

    if create_dirs:
        ensure_dir(output_path.parent)

    image.save(output_path)
    return output_path
