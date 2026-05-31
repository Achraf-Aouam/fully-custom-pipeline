"""
Utilities for bounding box transformations and rotations.
"""

import numpy as np
from typing import List, Tuple
import cv2


def rotate_bbox(
    bbox: List[float],
    angle: float,
    image_width: int,
    image_height: int,
    expand: bool = True,
) -> List[float]:
    """
    Rotate a bounding box around the center of an image.

    Args:
        bbox: Bounding box in format [x_min, y_min, x_max, y_max]
        angle: Rotation angle in degrees (positive = counter-clockwise)
        image_width: Width of the original image
        image_height: Height of the original image
        expand: Whether the image was expanded during rotation

    Returns:
        Rotated bounding box in format [x_min, y_min, x_max, y_max]
    """
    # Convert bbox to 4 corners
    x_min, y_min, x_max, y_max = bbox
    corners = np.array(
        [
            [x_min, y_min],  # Top-left
            [x_max, y_min],  # Top-right
            [x_max, y_max],  # Bottom-right
            [x_min, y_max],  # Bottom-left
        ],
        dtype=np.float32,
    )

    # Get rotation matrix
    center_x = image_width / 2
    center_y = image_height / 2

    # Get rotation matrix from OpenCV (angle in degrees, positive = counter-clockwise)
    rotation_matrix = cv2.getRotationMatrix2D((center_x, center_y), angle, 1.0)

    # If expand is True, we need to adjust for the new image size
    if expand:
        # Calculate new image dimensions
        cos = np.abs(rotation_matrix[0, 0])
        sin = np.abs(rotation_matrix[0, 1])

        new_width = int((image_height * sin) + (image_width * cos))
        new_height = int((image_height * cos) + (image_width * sin))

        # Adjust the rotation matrix to account for translation
        rotation_matrix[0, 2] += (new_width / 2) - center_x
        rotation_matrix[1, 2] += (new_height / 2) - center_y

    # Rotate all corners
    ones = np.ones(shape=(len(corners), 1))
    corners_homogeneous = np.hstack([corners, ones])
    rotated_corners = rotation_matrix.dot(corners_homogeneous.T).T

    # Get new bounding box from rotated corners
    x_coords = rotated_corners[:, 0]
    y_coords = rotated_corners[:, 1]

    new_x_min = float(np.min(x_coords))
    new_y_min = float(np.min(y_coords))
    new_x_max = float(np.max(x_coords))
    new_y_max = float(np.max(y_coords))

    return [new_x_min, new_y_min, new_x_max, new_y_max]


def rotate_detections(
    detections: List[dict],
    angle: float,
    image_width: int,
    image_height: int,
    expand: bool = True,
) -> List[dict]:
    """
    Rotate all bounding boxes in a list of detections.

    Args:
        detections: List of detection dictionaries with 'bbox' key
        angle: Rotation angle in degrees (positive = counter-clockwise)
        image_width: Width of the original image
        image_height: Height of the original image
        expand: Whether the image was expanded during rotation

    Returns:
        List of detections with rotated bounding boxes
    """
    rotated_detections = []

    for detection in detections:
        rotated_detection = detection.copy()

        if "bbox" in detection:
            rotated_detection["bbox"] = rotate_bbox(
                detection["bbox"], angle, image_width, image_height, expand
            )

        rotated_detections.append(rotated_detection)

    return rotated_detections


def get_rotated_image_dimensions(
    image_width: int, image_height: int, angle: float, expand: bool = True
) -> Tuple[int, int]:
    """
    Calculate the dimensions of a rotated image.

    Args:
        image_width: Width of the original image
        image_height: Height of the original image
        angle: Rotation angle in degrees
        expand: Whether the image is expanded during rotation

    Returns:
        Tuple of (new_width, new_height)
    """
    if not expand:
        return image_width, image_height

    # Convert angle to radians
    angle_rad = np.radians(angle)
    cos = np.abs(np.cos(angle_rad))
    sin = np.abs(np.sin(angle_rad))

    new_width = int((image_height * sin) + (image_width * cos))
    new_height = int((image_height * cos) + (image_width * sin))

    return new_width, new_height


def calculate_overlap_area_in_bbox1_area_ratio(bbox1, bbox2):
    # Calculate the intersection of the two bounding boxes
    x_left = max(bbox1[0], bbox2[0])
    y_top = max(bbox1[1], bbox2[1])
    x_right = min(bbox1[2], bbox2[2])
    y_bottom = min(bbox1[3], bbox2[3])

    if x_right < x_left or y_bottom < y_top:
        return 0.0

    intersection_area = (x_right - x_left) * (y_bottom - y_top)
    bbox1_area = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])

    if bbox1_area == 0:
        return 0.0

    return intersection_area / bbox1_area
