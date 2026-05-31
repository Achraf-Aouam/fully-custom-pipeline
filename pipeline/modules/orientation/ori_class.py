import os
import numpy as np
import cv2
from PIL import Image
import onnxruntime

# orientation classification

# Module-level ONNX session cache – one session per model path.
_onnx_session_cache: dict[str, onnxruntime.InferenceSession] = {}


def _get_onnx_session(model_path: str) -> onnxruntime.InferenceSession:
    """Return a cached InferenceSession, creating one on first call."""
    if model_path not in _onnx_session_cache:
        _onnx_session_cache[model_path] = onnxruntime.InferenceSession(model_path)
    return _onnx_session_cache[model_path]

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
    # Resize to 224x224
    img = cv2.resize(np_img, (224, 224), interpolation=cv2.INTER_LINEAR)
    # Convert to RGB if not already
    if len(img.shape) == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.mean() < 1 else img
    else:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    # Normalize to [0, 1]
    img = img.astype(np.float32) / 255.0
    # Apply mean and std normalization (ImageNet normalization)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std
    # Convert to CHW format
    img = img.transpose((2, 0, 1))
    # Add batch dimension
    img = np.expand_dims(img, axis=0)
    return img


def run_orientation_classification(image_input, model_path):
    """
    Run orientation classification on a single image
    Args:
        image_input (str|PIL.Image|np.ndarray): Path to the input image, PIL Image, or numpy array
        model_path (str): Path to the ONNX model file
    Returns:
        tuple: (label, confidence)
    """
    # Load the image
    if isinstance(image_input, str):
        image = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, Image.Image):
        image = image_input.convert("RGB")
    elif isinstance(image_input, np.ndarray):
        # Convert numpy array to PIL Image
        image = Image.fromarray(image_input).convert("RGB")
    else:
        raise ValueError("Image input must be a file path, PIL Image, or numpy array")
    # Preprocess the image
    processed_img = preprocess_image(image)
    # Load the ONNX model (cached)
    session = _get_onnx_session(model_path)
    # Run inference
    result = session.run(None, {"x": processed_img})
    # Get the predicted class and confidence
    output = result[0]  # The first output of the model
    idx = np.argmax(output, axis=1)[0]
    conf = float(np.max(output, axis=1)[0])
    # Map the index to orientation labels (0: 0 degrees, 1: 90 degrees, 2: 180 degrees, 3: 270 degrees)
    angles = [0, 90, 180, 270]
    label = angles[idx]
    return label, conf


if __name__ == "__main__":
    # Hardcoded paths
    image_path = "page_2.png"
    model_path = "PP-LCNet_x1_0_doc_ori.onnx"

    if not os.path.exists(image_path):
        print(f"Error: Image file '{image_path}' does not exist.")
        exit(1)
    if not os.path.exists(model_path):
        print(f"Error: Model file '{model_path}' does not exist.")
        exit(1)
    print(f"Running orientation classification on '{image_path}'...")
    # Run the classification
    label, confidence = run_orientation_classification(image_path, model_path)
    print(f"\nClassification result:")
    print(f"  Label: {label} degrees")
    print(f"  Confidence: {confidence:.3f}")
    print(f"  Recommended rotation: {label} degrees")
