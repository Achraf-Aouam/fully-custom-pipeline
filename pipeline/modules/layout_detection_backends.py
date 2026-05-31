"""
Layout Detection Backend Implementations

Provides PyTorch, ONNX Runtime, and OpenVINO backends for layout detection.
Based on benchmarking results showing 2x speedup with OpenVINO.
"""

import cv2
import numpy as np
import torch
from typing import List, Dict, Any
from abc import ABC, abstractmethod

from doclayout_yolo.data.augment import LetterBox
from doclayout_yolo.utils import ops


class LayoutDetectorBackend(ABC):
    """Abstract base class for layout detection backends."""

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
    ):
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.img_size = img_size

    @abstractmethod
    def _load_model(self):
        """Load the model."""
        pass

    @abstractmethod
    def _inference(self, img_array: np.ndarray) -> np.ndarray:
        """Run inference on preprocessed image."""
        pass

    def _preprocess_image(self, image_input):
        """
        Preprocess an image for inference.

        Args:
            image_input: Either a file path (str) or numpy array (H, W, C) in RGB format

        Returns:
            Tuple of (preprocessed_array, original_shape)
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

        # Convert to tensor format
        img = img.transpose((2, 0, 1))[::-1]  # HWC to CHW, BGR to RGB
        img = np.ascontiguousarray(img)
        img = img.astype(np.float32)
        img /= 255.0  # Normalize to [0, 1]
        img = np.expand_dims(img, axis=0)  # Add batch dimension

        return img, orig_shape

    def _postprocess_predictions(self, preds, orig_shape, img_shape):
        """Postprocess model predictions."""
        # Convert numpy array to torch tensor for NMS if needed
        if isinstance(preds, np.ndarray):
            preds_tensor = torch.from_numpy(preds)
        else:
            preds_tensor = preds

        # Apply non-maximum suppression
        preds_nms = ops.non_max_suppression(
            preds_tensor,
            self.conf_threshold,
            self.iou_threshold,
            agnostic=False,
            max_det=300,
            classes=None,
        )

        # Scale bounding boxes back to original image size
        if len(preds_nms) > 0 and len(preds_nms[0]) > 0:
            preds_nms[0][:, :4] = ops.scale_boxes(
                img_shape, preds_nms[0][:, :4], orig_shape
            )

        return preds_nms[0] if len(preds_nms) > 0 else torch.empty(0, 6)

    def detect(self, image_input) -> List[Dict[str, Any]]:
        """
        Perform layout detection on an image.

        Args:
            image_input: Either a file path (str) or numpy array (H, W, C) in RGB format

        Returns:
            List of detection dictionaries with bbox, confidence, and class
        """
        # Preprocess the image
        img_array, orig_shape = self._preprocess_image(image_input)

        # Run inference (backend-specific)
        preds = self._inference(img_array)

        # Handle different output formats
        if isinstance(preds, dict):
            if "one2one" in preds:
                preds = preds["one2one"]
            elif "one2many" in preds:
                preds = preds["one2many"]
            else:
                key = list(preds.keys())[0]
                preds = preds[key]

        if isinstance(preds, (list, tuple)):
            preds = preds[0]

        # Postprocess predictions
        detections_tensor = self._postprocess_predictions(
            preds, orig_shape, img_array.shape[2:]
        )

        # Convert detections to a list of dicts
        detections = []
        for det in detections_tensor:
            x1, y1, x2, y2 = map(int, det[:4])
            conf = float(det[4])
            cls = int(det[5])
            class_name = self.CLASS_NAMES.get(cls, f"unknown_{cls}")
            detections.append(
                {"bbox": [x1, y1, x2, y2], "conf": conf, "class": class_name}
            )

        return detections


class LayoutDetectorPyTorch(LayoutDetectorBackend):
    """PyTorch backend for layout detection."""

    def __init__(
        self,
        model_path: str,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        img_size: int = 1280,
        device: str = "cuda",
    ):
        super().__init__(model_path, conf_threshold, iou_threshold, img_size)
        self.device = (
            device if (device == "cpu" or not torch.cuda.is_available()) else "cuda"
        )
        self.model, self.ckpt = self._load_model()

    def _load_model(self):
        """Load the PyTorch model."""
        from doclayout_yolo.nn.tasks import attempt_load_one_weight

        print(f"[PyTorch] Loading model from {self.model_path}...")
        model, ckpt = attempt_load_one_weight(self.model_path)
        model = model.to(self.device)
        model.eval()
        print(f"[PyTorch] Model loaded on {self.device}")
        return model, ckpt

    def _preprocess_image(self, image_input):
        """Preprocess image to PyTorch tensor."""
        img_array, orig_shape = super()._preprocess_image(image_input)
        # Convert to torch tensor and move to device
        img_tensor = torch.from_numpy(img_array).to(self.device)
        return img_tensor, orig_shape

    def _inference(self, img_tensor: torch.Tensor) -> torch.Tensor:
        """Run PyTorch inference."""
        with torch.no_grad():
            preds = self.model(img_tensor)
        return preds


class LayoutDetectorONNX(LayoutDetectorBackend):
    """ONNX Runtime backend for layout detection."""

    def __init__(
        self,
        model_path: str,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        img_size: int = 1280,
    ):
        super().__init__(model_path, conf_threshold, iou_threshold, img_size)
        self.session = self._load_model()

    def _load_model(self):
        """Load the ONNX model."""
        import onnxruntime as ort

        print(f"[ONNX] Loading model from {self.model_path}...")
        session = ort.InferenceSession(
            self.model_path, providers=["CPUExecutionProvider"]
        )
        print(f"[ONNX] Model loaded")
        return session

    def _inference(self, img_array: np.ndarray) -> np.ndarray:
        """Run ONNX inference."""
        input_name = self.session.get_inputs()[0].name
        outputs = self.session.run(None, {input_name: img_array})
        return outputs[0]


class LayoutDetectorOpenVINO(LayoutDetectorBackend):
    """OpenVINO backend for layout detection (2x faster than PyTorch)."""

    def __init__(
        self,
        model_path: str,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        img_size: int = 1280,
        device: str = "CPU",
    ):
        super().__init__(model_path, conf_threshold, iou_threshold, img_size)
        self.device = device
        self.model, self.infer_request = self._load_model()

    def _load_model(self):
        """Load the OpenVINO model."""
        from openvino.runtime import Core

        print(f"[OpenVINO] Loading model from {self.model_path}...")
        ie = Core()
        model = ie.compile_model(self.model_path, self.device)
        infer_request = model.create_infer_request()
        print(f"[OpenVINO] Model loaded on {self.device}")
        return model, infer_request

    def _inference(self, img_array: np.ndarray) -> np.ndarray:
        """Run OpenVINO inference."""
        input_layer = self.model.input(0)
        output_layer = self.model.output(0)
        result = self.infer_request.infer({input_layer: img_array})
        return result[output_layer]
