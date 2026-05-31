"""
I/O Utilities

Provides file I/O operations for the enhanced pipeline.
"""

import json
import pickle
from pathlib import Path
from typing import Union, Optional, Any, Dict
import numpy as np
from PIL import Image
import cv2


def ensure_dir(path: Union[str, Path]) -> Path:
    """
    Ensure directory exists, create if not.

    Args:
        path: Directory path

    Returns:
        Path object
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_output_path(
    base_dir: Union[str, Path], filename: str, subfolder: Optional[str] = None
) -> Path:
    """
    Get output file path, creating directories as needed.

    Args:
        base_dir: Base output directory
        filename: Output filename
        subfolder: Optional subfolder within base_dir

    Returns:
        Complete output path
    """
    base_path = Path(base_dir)

    if subfolder:
        base_path = base_path / subfolder

    ensure_dir(base_path)
    return base_path / filename


def load_image(
    path: Union[str, Path], mode: str = "RGB"
) -> Union[Image.Image, np.ndarray]:
    """
    Load image from file.

    Args:
        path: Image file path
        mode: PIL image mode ("RGB", "L", etc.) or "numpy" to return numpy array

    Returns:
        PIL Image or numpy array if mode="numpy"
    """
    img = Image.open(path)

    # Special handling for numpy mode
    if mode == "numpy":
        # Convert to RGB first, then to numpy array
        img_rgb = img.convert("RGB")
        return np.array(img_rgb)

    # Standard PIL mode conversion
    if mode:
        img = img.convert(mode)
    return img


def save_image(
    image: Union[Image.Image, np.ndarray],
    path: Union[str, Path],
    create_dirs: bool = True,
) -> Path:
    """
    Save image to file.

    Args:
        image: PIL Image or numpy array
        path: Output file path
        create_dirs: Whether to create parent directories

    Returns:
        Path where image was saved
    """
    path = Path(path)

    if create_dirs:
        ensure_dir(path.parent)

    if isinstance(image, np.ndarray):
        # Convert numpy to PIL
        if len(image.shape) == 2:
            # Grayscale
            img = Image.fromarray(image, mode="L")
        else:
            # Color image - check if BGR (from OpenCV)
            if image.shape[2] == 3:
                # Assume BGR, convert to RGB
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(image_rgb, mode="RGB")
            else:
                img = Image.fromarray(image)
    else:
        img = image

    img.save(path)
    return path


def save_json(
    data: Any,
    path: Union[str, Path],
    indent: Optional[int] = 2,
    create_dirs: bool = True,
) -> Path:
    """
    Save data as JSON file.

    Args:
        data: Data to save (must be JSON serializable)
        path: Output file path
        indent: JSON indentation (None for compact)
        create_dirs: Whether to create parent directories

    Returns:
        Path where JSON was saved
    """
    path = Path(path)

    if create_dirs:
        ensure_dir(path.parent)

    # Convert numpy types to native Python types
    data = _convert_for_json(data)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)

    return path


def load_json(path: Union[str, Path]) -> Any:
    """
    Load data from JSON file.

    Args:
        path: JSON file path

    Returns:
        Loaded data
    """
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_pickle(data: Any, path: Union[str, Path], create_dirs: bool = True) -> Path:
    """
    Save data as pickle file.

    Args:
        data: Data to save
        path: Output file path
        create_dirs: Whether to create parent directories

    Returns:
        Path where pickle was saved
    """
    path = Path(path)

    if create_dirs:
        ensure_dir(path.parent)

    with open(path, "wb") as f:
        pickle.dump(data, f)

    return path


def load_pickle(path: Union[str, Path]) -> Any:
    """
    Load data from pickle file.

    Args:
        path: Pickle file path

    Returns:
        Loaded data
    """
    with open(path, "rb") as f:
        return pickle.load(f)


def _convert_for_json(obj: Any) -> Any:
    """
    Convert object to JSON-serializable format.

    Args:
        obj: Object to convert

    Returns:
        JSON-serializable version
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    elif isinstance(obj, dict):
        return {key: _convert_for_json(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_convert_for_json(item) for item in obj]
    elif isinstance(obj, Path):
        return str(obj)
    else:
        return obj


def list_files(
    directory: Union[str, Path],
    extensions: Optional[list[str]] = None,
    recursive: bool = False,
) -> list[Path]:
    """
    List files in directory with optional filtering.

    Args:
        directory: Directory to search
        extensions: File extensions to include (e.g., ['.png', '.jpg'])
        recursive: Whether to search recursively

    Returns:
        List of matching file paths
    """
    directory = Path(directory)

    if not directory.exists():
        return []

    if recursive:
        pattern = "**/*"
    else:
        pattern = "*"

    files = []
    for path in directory.glob(pattern):
        if path.is_file():
            if extensions is None or path.suffix.lower() in [
                ext.lower() for ext in extensions
            ]:
                files.append(path)

    return sorted(files)


def get_relative_path(path: Union[str, Path], base: Union[str, Path]) -> Path:
    """
    Get relative path from base directory.

    Args:
        path: Target path
        base: Base directory

    Returns:
        Relative path
    """
    try:
        return Path(path).relative_to(base)
    except ValueError:
        # If paths are not relative, return original
        return Path(path)


def sanitize_filename(filename: str, replacement: str = "_") -> str:
    """
    Sanitize filename by removing invalid characters.

    Args:
        filename: Original filename
        replacement: Character to replace invalid chars with

    Returns:
        Sanitized filename
    """
    import re

    # Remove invalid characters
    invalid_chars = r'[<>:"/\\|?*]'
    sanitized = re.sub(invalid_chars, replacement, filename)

    # Remove leading/trailing spaces and dots
    sanitized = sanitized.strip(". ")

    return sanitized if sanitized else "unnamed"
