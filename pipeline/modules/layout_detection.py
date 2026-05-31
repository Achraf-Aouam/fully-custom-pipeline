"""
Layout Detection Component

Handles document layout detection using DocLayout-YOLO model.
Supports multiple backends: PyTorch, ONNX Runtime, and OpenVINO (2x faster).
"""

import torch
import cv2
import numpy as np
from typing import List, Dict, Any, Literal

from doclayout_yolo.nn.tasks import attempt_load_one_weight
from doclayout_yolo.data.augment import LetterBox
from doclayout_yolo.utils import ops


class LayoutDetector:
    """
    Layout detection component using DocLayout-YOLO model.

    Supports multiple backends:
    - 'torch': Original PyTorch implementation (default)
    - 'onnx': ONNX Runtime (requires .onnx model)
    - 'openvino': OpenVINO (2x faster, requires .xml model)
    """

    # Class names for the DocLayout-YOLO model
    CLASS_NAMES = {
        0: "title",
        1: "plain text",
        2: "abandon",
        3: "figure",
        4: "figure_caption",
        5: "table",
        6: "table_caption",
        7: "table_footnote",
        8: "isolate_formula",
        9: "formula_caption",
    }

    def __init__(
        self,
        model_path: str,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        img_size: int = 1280,
        device: str = "cuda",
        backend: Literal["torch", "onnx", "openvino"] = "torch",
    ):
        """
        Initialize the layout detector.

        Args:
            model_path: Path to the model file (.pt for torch, .onnx for onnx, .xml for openvino)
            conf_threshold: Confidence threshold for detections
            iou_threshold: IoU threshold for NMS
            img_size: Input image size for the model
            device: Device to run inference on ('cuda', 'cpu', or 'cuda:0')
            backend: Backend to use ('torch', 'onnx', or 'openvino')
        """
        self.backend_name = backend
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.img_size = img_size
        self.device = (
            device if (device == "cpu" or not torch.cuda.is_available()) else "cuda"
        )

        # Initialize the appropriate backend
        self._backend = self._create_backend()

    def _create_backend(self):
        """Create the appropriate backend implementation."""
        from .layout_detection_backends import (
            LayoutDetectorPyTorch,
            LayoutDetectorONNX,
            LayoutDetectorOpenVINO,
        )

        if self.backend_name == "torch":
            return LayoutDetectorPyTorch(
                self.model_path,
                self.conf_threshold,
                self.iou_threshold,
                self.img_size,
                self.device,
            )
        elif self.backend_name == "onnx":
            return LayoutDetectorONNX(
                self.model_path,
                self.conf_threshold,
                self.iou_threshold,
                self.img_size,
            )
        elif self.backend_name == "openvino":
            # Map PyTorch device names to OpenVINO device names
            openvino_device = "GPU" if "cuda" in self.device.lower() else "CPU"
            return LayoutDetectorOpenVINO(
                self.model_path,
                self.conf_threshold,
                self.iou_threshold,
                self.img_size,
                openvino_device,
            )
        else:
            raise ValueError(
                f"Unknown backend: {self.backend_name}. Choose from 'torch', 'onnx', or 'openvino'."
            )

    def _load_model(self):
        """Load the DocLayout-YOLO model (legacy PyTorch method)."""
        print(f"Loading model from {self.model_path}...")

        # Load the model using the DocLayout-YOLO utility function
        model, ckpt = attempt_load_one_weight(self.model_path)

        # Move model to the specified device
        model = model.to(self.device)

        # Set the model to evaluation mode
        model.eval()

        print("Model loaded successfully!")
        print(f"Model type: {type(model)}")
        print(f"Model device: {next(model.parameters()).device}")

        return model, ckpt

    def _preprocess_image(self, image_input):
        """
        Preprocess an image for inference.

        Args:
            image_input: Either a file path (str) or numpy array (H, W, C) in RGB format
        """
        # Load image if path, otherwise use numpy array directly
        if isinstance(image_input, str):
            img = cv2.imread(image_input)
            if img is None:
                raise ValueError(f"Could not load image from {image_input}")
            # Convert BGR to RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        elif isinstance(image_input, np.ndarray):
            # Assume input is already in RGB format
            img = image_input.copy()
        else:
            raise ValueError("image_input must be a file path (str) or numpy array")

        # Store original image shape
        orig_shape = img.shape

        # Resize image using LetterBox to maintain aspect ratio
        letterbox = LetterBox(self.img_size, auto=False, stride=32)
        img = letterbox(image=img)

        # Convert to tensor
        img = img.transpose((2, 0, 1))[::-1]  # HWC to CHW, BGR to RGB
        img = np.ascontiguousarray(img)
        img = torch.from_numpy(img)
        img = img.float()  # Convert to float32
        img /= 255.0  # Normalize to [0, 1]
        img = img.unsqueeze(0)  # Add batch dimension

        # Move tensor to the specified device
        img = img.to(self.device)

        return img, orig_shape

    def _postprocess_predictions(self, preds, orig_shape, img_shape):
        """Postprocess model predictions."""
        # Apply non-maximum suppression
        preds = ops.non_max_suppression(
            preds,
            self.conf_threshold,
            self.iou_threshold,
            agnostic=False,
            max_det=300,
            classes=None,
        )

        # Scale bounding boxes back to original image size
        if len(preds) > 0 and len(preds[0]) > 0:
            preds[0][:, :4] = ops.scale_boxes(img_shape, preds[0][:, :4], orig_shape)

        return preds[0] if len(preds) > 0 else torch.empty(0, 6)

    def detect(self, image_input) -> List[Dict[str, Any]]:
        """
        Perform layout detection on an image.

        Args:
            image_input: Either a file path (str) or numpy array (H, W, C) in RGB format

        Returns:
            List of detection dictionaries with bbox, confidence, and class
        """
        # Delegate to the backend implementation
        return self._backend.detect(image_input)

    def save_visualization(
        self, image_path: str, detections: List[Dict[str, Any]], output_path: str
    ):
        """
        Save a visualization of the layout detections.

        Args:
            image_path: Path to the original image
            detections: List of detection dictionaries
            output_path: Path to save the visualization
        """
        # Load original image
        image = cv2.imread(image_path)
        output_image = image.copy()

        # Draw bounding boxes and labels
        for detection in detections:
            x0, y0, x1, y1 = [int(c) for c in detection["bbox"]]
            class_name = detection["class"]
            conf = detection["conf"]

            # Draw bounding box
            cv2.rectangle(output_image, (x0, y0), (x1, y1), (0, 255, 0), 2)

            # Draw label
            label = f"{class_name}: {conf:.2f}"
            cv2.putText(
                output_image,
                label,
                (x0, y0 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

        cv2.imwrite(output_path, output_image)
        print(f"Layout visualization saved to {output_path}")
