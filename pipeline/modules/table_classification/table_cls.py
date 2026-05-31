import os
import numpy as np
import cv2
from PIL import Image
import onnxruntime
from typing import Literal

# table classification as wired or wireless
# Supports ONNX Runtime and OpenVINO backends

# Module-level session caches – one session per (model_path, backend) pair.
_onnx_session_cache: dict[str, onnxruntime.InferenceSession] = {}
_openvino_model_cache: dict[str, object] = {}


def _get_onnx_session(model_path: str) -> onnxruntime.InferenceSession:
    """Return a cached ONNX InferenceSession."""
    if model_path not in _onnx_session_cache:
        _onnx_session_cache[model_path] = onnxruntime.InferenceSession(model_path)
    return _onnx_session_cache[model_path]


def _get_openvino_model(model_path: str):
    """Return a cached compiled OpenVINO model."""
    if model_path not in _openvino_model_cache:
        from openvino.runtime import Core
        ie = Core()
        _openvino_model_cache[model_path] = ie.compile_model(model_path, "CPU")
    return _openvino_model_cache[model_path]


def preprocess_image(input_img):
    """Preprocess the image to match the model's requirements."""
    if isinstance(input_img, Image.Image):
        np_img = np.asarray(input_img)
    elif isinstance(input_img, np.ndarray):
        np_img = input_img
    else:
        raise ValueError("Input must be a PIL Image or numpy array.")

    # Ensure image is RGB (3 channels)
    if len(np_img.shape) == 2:  # Grayscale
        np_img = cv2.cvtColor(np_img, cv2.COLOR_GRAY2RGB)
    elif np_img.shape[2] == 1:  # Single channel
        np_img = cv2.cvtColor(np_img, cv2.COLOR_GRAY2RGB)
    elif np_img.shape[2] == 4:  # RGBA
        np_img = cv2.cvtColor(np_img, cv2.COLOR_RGBA2RGB)

    # Enlarge the image so that its shortest side is 256
    h, w = np_img.shape[:2]
    scale = 256 / min(h, w)
    h_resize = round(h * scale)
    w_resize = round(w * scale)
    img = cv2.resize(np_img, (w_resize, h_resize), interpolation=cv2.INTER_LINEAR)

    # Resize to a 224x224 square
    h, w = img.shape[:2]
    cw, ch = 224, 224
    x1 = max(0, (w - cw) // 2)
    y1 = max(0, (h - ch) // 2)
    x2 = min(w, x1 + cw)
    y2 = min(h, y1 + ch)

    if w < cw or h < ch:
        raise ValueError(
            f"Input image ({w}, {h}) smaller than the target size ({cw}, {ch})."
        )

    img = img[y1:y2, x1:x2, ...]

    # Normalization
    img = img.astype(np.float32)
    img = img / 255.0  # Normalize to [0, 1]

    # Apply mean and std normalization
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = (img - mean) / std

    # Convert to CHW format
    img = img.transpose((2, 0, 1))

    # Add batch dimension
    img = np.expand_dims(img, axis=0)

    # Ensure the array is float32 (required by ONNX model)
    img = img.astype(np.float32)

    return img


def run_table_classification(
    image_path, model_path, backend: Literal["onnxruntime", "openvino"] = "onnxruntime"
):
    """
    Run table classification on a single image

    Args:
        image_path (str, PIL.Image.Image, or np.ndarray): Input image
            - str: Path to the input image file
            - PIL.Image.Image: PIL Image object
            - np.ndarray: Numpy array (OpenCV/image slice format)
        model_path (str): Path to the model file (.onnx or .xml)
        backend (str): Backend to use ('onnxruntime' or 'openvino')

    Returns:
        tuple: (label, confidence)
    """
    # Unified input handling - normalize all inputs to PIL Image
    if isinstance(image_path, str):
        # Load from file path
        image = Image.open(image_path).convert("RGB")
    elif isinstance(image_path, Image.Image):
        # Already a PIL Image
        image = image_path.convert("RGB")
    elif isinstance(image_path, np.ndarray):
        # Convert numpy array to PIL Image
        # Handle different channel formats
        if len(image_path.shape) == 2:  # Grayscale
            image = Image.fromarray(image_path).convert("RGB")
        elif len(image_path.shape) == 3:
            if image_path.shape[2] == 3:  # RGB
                image = Image.fromarray(image_path).convert("RGB")
            elif image_path.shape[2] == 4:  # RGBA
                image = Image.fromarray(image_path).convert("RGB")
            else:
                raise ValueError(
                    f"Unsupported number of channels: {image_path.shape[2]}"
                )
        else:
            raise ValueError(f"Unsupported array shape: {image_path.shape}")
    else:
        raise ValueError(
            f"Image input must be a file path (str), PIL Image, or numpy array. "
            f"Got {type(image_path)}"
        )

    # Preprocess the image
    processed_img = preprocess_image(image)

    # Run inference based on backend (sessions are cached at module level)
    if backend == "onnxruntime":
        session = _get_onnx_session(model_path)
        result = session.run(None, {"x": processed_img})
        output = result[0]
    elif backend == "openvino":
        model = _get_openvino_model(model_path)
        infer_request = model.create_infer_request()
        result = infer_request.infer({model.input(0): processed_img})
        output = result[model.output(0)]
    else:
        raise ValueError(
            f"Unknown backend: {backend}. Choose 'onnxruntime' or 'openvino'."
        )

    # Get the predicted class and confidence
    output_array = np.array(output)  # Convert to numpy array for operations
    idx = np.argmax(output_array, axis=1)[0]
    conf = float(np.max(output_array, axis=1)[0])

    # Map the index to labels
    labels = ["WiredTable", "WirelessTable"]  # Based on your AtomicModel labels
    label = labels[idx]

    return label, conf


if __name__ == "__main__":
    # Hardcoded paths
    image_path = "table_example.png"
    model_path = "PP-LCNet_x1_0_table_cls.onnx"

    if not os.path.exists(image_path):
        print(f"Error: Image file '{image_path}' does not exist.")
        exit(1)

    if not os.path.exists(model_path):
        print(f"Error: Model file '{model_path}' does not exist.")
        exit(1)

    print(f"Running table classification on '{image_path}'...")

    # Run the classification
    label, confidence = run_table_classification(image_path, model_path)

    print(f"\nClassification result:")
    print(f"  Label: {label}")
    print(f"  Confidence: {confidence:.3f}")
    print(f"  Table Type: {label}")
