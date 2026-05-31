import cv2
import numpy as np
from PIL import Image, ImageFilter


def detect_table_rotation(image_path):
    """
    Detect the rotation angle of a table in an image by analyzing border lines.

    Args:
        image_path: Path to the input image

    Returns:
        rotation_angle: Angle in degrees to rotate the image to make it upright
    """
    # Read image
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape

    # Apply edge detection
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)

    # Detect lines using Hough Transform - require longer lines
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=110, minLineLength=width * 0.25, maxLineGap=15
    )

    if lines is None:
        print("No lines detected, returning 0 rotation")
        return 0

    # Filter and calculate angles for horizontal table lines only
    horizontal_angles = []

    for line in lines:
        x1, y1, x2, y2 = line[0]

        # Calculate line length and angle
        length = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

        if x2 - x1 != 0:
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        else:
            angle = 90

        # Normalize to [-90, 90]
        while angle > 90:
            angle -= 180
        while angle < -90:
            angle += 180

        # Only consider nearly horizontal lines (within ±10 degrees of horizontal)
        # These are the main table row separators
        if abs(angle) < 10 and length > width * 0.25:
            horizontal_angles.append(angle)

    if len(horizontal_angles) == 0:
        print("No horizontal table lines detected, trying all long lines...")
        # Fallback to all lines
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x2 - x1 != 0:
                angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            else:
                angle = 90
            if angle > 45:
                angle = angle - 90
            elif angle < -45:
                angle = angle + 90
            horizontal_angles.append(angle)

    # Use robust statistics to filter outliers
    # Method: Median Absolute Deviation (MAD) - very robust to outliers
    median_angle = np.median(horizontal_angles)
    mad = np.median(np.abs(np.array(horizontal_angles) - median_angle))

    # Filter outliers: keep values within 2 MAD from median
    # MAD threshold of 2-3 is standard for outlier detection
    if mad > 0:
        threshold = 2.5 * mad
        filtered_angles = [
            a for a in horizontal_angles if abs(a - median_angle) <= threshold
        ]
    else:
        # If MAD is 0 (all values identical), use all values
        filtered_angles = horizontal_angles

    # Use mean of filtered angles for final result
    rotation_angle = np.mean(filtered_angles) if filtered_angles else median_angle

    print(f"Detected rotation angle: {rotation_angle:.2f} degrees")
    print(f"Horizontal table lines used: {len(horizontal_angles)}")
    print(f"After outlier filtering: {len(filtered_angles)} lines")
    print(f"Median: {median_angle:.2f}, MAD: {mad:.2f}")
    print(f"Angles before filtering: {[f'{a:.2f}' for a in sorted(horizontal_angles)]}")
    print(f"Angles after filtering: {[f'{a:.2f}' for a in sorted(filtered_angles)]}")

    return rotation_angle * 0.9


def rotate_and_save(image_path, output_path, angle):
    """
    Rotate an image by the specified angle and save it with high-quality anti-aliasing.

    Args:
        image_path: Path to input image
        output_path: Path to save rotated image
        angle: Rotation angle in degrees (positive = counter-clockwise)
    """
    # Open with PIL for high-quality rotation
    img = Image.open(image_path)

    # Convert to RGBA for better quality if it's not already
    if img.mode != "RGBA":
        img = img.convert("RGBA")

    # Rotate with high-quality bicubic resampling (LANCZOS/BICUBIC provides anti-aliasing)
    # Image.Resampling.BICUBIC provides smooth anti-aliased edges during rotation

    print(f"angle used after ratio : {angle}")
    rotated = img.rotate(
        angle,
        expand=False,
        resample=Image.Resampling.BICUBIC,
        fillcolor=(255, 255, 255, 255),
    )

    # Convert back to RGB for saving (removes alpha channel)
    rotated_rgb = Image.new("RGB", rotated.size, (255, 255, 255))
    rotated_rgb.paste(
        rotated, mask=rotated.split()[3] if rotated.mode == "RGBA" else None
    )

    # Save with high quality
    rotated_rgb.save(output_path, quality=95, dpi=(300, 300))
    print(f"Rotated image saved to: {output_path}")


if __name__ == "__main__":
    # ============= CONFIGURATION =============
    input_image = "image.png"
    output_image = "corrected_image.png"
    # =========================================

    # Detect rotation angle
    rotation_angle = detect_table_rotation(input_image)

    # Apply rotation correction
    rotate_and_save(input_image, output_image, rotation_angle)

    print("\nRotation correction complete!")
