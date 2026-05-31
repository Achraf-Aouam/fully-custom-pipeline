"""Simplified PaddleOCR PyTorch implementation for English/French OCR."""

import os
import math
from pathlib import Path
import torch
import numpy as np
import cv2
import yaml

# Handle both package and script imports
try:
    from .base_model import BaseModel
    from .preprocessing import NormalizeImage, ToCHWImage, DetResizeForTest
    from .postprocessing import DBPostProcess, CTCLabelDecode
except ImportError:
    from base_model import BaseModel
    from preprocessing import NormalizeImage, ToCHWImage, DetResizeForTest
    from postprocessing import DBPostProcess, CTCLabelDecode

# Optional configuration import
try:
    from .config_params import OCRConfig

    USE_CONFIG = True
except ImportError:
    try:
        from config_params import OCRConfig

        USE_CONFIG = True
    except ImportError:
        USE_CONFIG = False
        OCRConfig = None


class BaseOCR:
    """Base class for OCR models (detection/recognition)."""

    def __init__(self, config, device="cuda"):
        """
        Args:
            config: Model architecture configuration dict
            device: 'cuda' or 'cpu'
        """
        self.config = config
        self.device = device if torch.cuda.is_available() else "cpu"
        self.model = None

    def build_model(self, **kwargs):
        """Build the neural network architecture."""
        self.model = BaseModel(self.config, **kwargs)
        self.model.to(self.device)
        self.model.eval()

    def load_weights(self, weights_path):
        """Load pretrained weights from .pth file."""
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Weights file not found: {weights_path}")

        state_dict = torch.load(
            weights_path, map_location=self.device, weights_only=True
        )
        self.model.load_state_dict(state_dict)
        print(f"Loaded weights from: {weights_path}")

    def inference(self, inputs):
        """Run inference on preprocessed inputs."""
        with torch.no_grad():
            return self.model(inputs)


class TextDetector(BaseOCR):
    """Text detection model."""

    def __init__(
        self,
        config,
        device="cuda",
        det_limit_side_len=None,
        det_limit_type=None,
        thresh=None,
        box_thresh=None,
        max_candidates=None,
        unclip_ratio=None,
        use_dilation=None,
        score_mode=None,
        min_size=None,
        batch_strategy=None,
    ):
        """
        Args:
            config: Detection model config
            device: 'cuda' or 'cpu'
            det_limit_side_len: Limit for resizing input images (default: 960 or from config_params)
            det_limit_type: 'max' or 'min' (default: 'max' or from config_params)
            thresh: Binary threshold (default: 0.3 or from config_params)
            box_thresh: Box confidence threshold (default: 0.7 or from config_params)
            max_candidates: Max detection candidates (default: 1000 or from config_params)
            unclip_ratio: Box expansion ratio (default: 1.5 or from config_params)
            use_dilation: Whether to use dilation (default: False or from config_params)
            score_mode: 'fast' or 'slow' (default: 'fast' or from config_params)
            min_size: Minimum box size in pixels (default: 3 or from config_params)
        """
        super().__init__(config, device)

        # Use config_params if available, otherwise use defaults
        if USE_CONFIG and OCRConfig is not None:
            self.det_limit_side_len = (
                det_limit_side_len
                if det_limit_side_len is not None
                else OCRConfig.DET_LIMIT_SIDE_LEN
            )
            self.det_limit_type = (
                det_limit_type
                if det_limit_type is not None
                else OCRConfig.DET_LIMIT_TYPE
            )
            preproc_params = OCRConfig.get_detection_preprocessing_params()
            det_params = OCRConfig.get_detection_params()

            # Override with any explicitly passed parameters
            if thresh is not None:
                det_params["thresh"] = thresh
            if box_thresh is not None:
                det_params["box_thresh"] = box_thresh
            if max_candidates is not None:
                det_params["max_candidates"] = max_candidates
            if unclip_ratio is not None:
                det_params["unclip_ratio"] = unclip_ratio
            if use_dilation is not None:
                det_params["use_dilation"] = use_dilation
            if score_mode is not None:
                det_params["score_mode"] = score_mode
            if min_size is not None:
                det_params["min_size"] = min_size
        else:
            # Use hardcoded defaults when config_params is not available
            self.det_limit_side_len = (
                det_limit_side_len if det_limit_side_len is not None else 960
            )
            self.det_limit_type = (
                det_limit_type if det_limit_type is not None else "max"
            )
            preproc_params = {
                "scale": 1.0 / 255.0,
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
            }
            det_params = {
                "thresh": thresh if thresh is not None else 0.3,
                "box_thresh": box_thresh if box_thresh is not None else 0.7,
                "max_candidates": (
                    max_candidates if max_candidates is not None else 1000
                ),
                "unclip_ratio": unclip_ratio if unclip_ratio is not None else 1.5,
                "use_dilation": use_dilation if use_dilation is not None else False,
                "score_mode": score_mode if score_mode is not None else "fast",
                "min_size": min_size if min_size is not None else 3,
            }

        # Store batch strategy
        if USE_CONFIG and OCRConfig is not None:
            self.batch_strategy = (
                batch_strategy
                if batch_strategy is not None
                else OCRConfig.DET_BATCH_STRATEGY
            )
        else:
            self.batch_strategy = (
                batch_strategy if batch_strategy is not None else "dynamic"
            )

        # Build model
        self.build_model()

        # Setup preprocessing
        self.preprocess_ops = [
            DetResizeForTest(
                limit_side_len=self.det_limit_side_len, limit_type=self.det_limit_type
            ),
            NormalizeImage(
                scale=preproc_params["scale"],
                mean=preproc_params["mean"],
                std=preproc_params["std"],
                order="hwc",
            ),
            ToCHWImage(),
        ]

        # Setup postprocessing
        self.postprocess = DBPostProcess(**det_params)

        # Store params for debugging
        self._det_params = det_params
        self._det_limit_side_len = self.det_limit_side_len
        self._det_limit_type = self.det_limit_type

    def __call__(self, img):
        """
        Detect text regions in image.

        Args:
            img: Input image (numpy array, BGR format)

        Returns:
            boxes: List of text boxes as [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
        """
        ori_h, ori_w = img.shape[:2]

        # Preprocess
        data = {"image": img}
        for op in self.preprocess_ops:
            data = op(data)
            if data is None:
                return None

        img_tensor = torch.from_numpy(data["image"]).unsqueeze(0).float()
        img_tensor = img_tensor.to(self.device)
        shape_list = np.array([data["shape"]]).astype("float32")

        # Inference
        preds = self.inference(img_tensor)

        # Postprocess
        post_result = self.postprocess(preds, shape_list)
        boxes = post_result[0]["points"]

        # Scale boxes back to original image size
        if boxes is not None and len(boxes) > 0:
            ratio_h = ori_h / data["shape"][0]
            ratio_w = ori_w / data["shape"][1]
            boxes = boxes * [ratio_w, ratio_h]

        return boxes

    def batch_detect(self, img_list):
        """
        Detect text regions in multiple images (batched inference).

        Supports two strategies:
        - 'dynamic': Groups images by size, processes same-sized images together (default)
        - 'padded': Pads all images to max size, processes all together

        Args:
            img_list: List of input images (numpy arrays, BGR format)

        Returns:
            List of boxes for each image, where each is [[x1,y1], [x2,y2], [x3,y3], [x4,y4]] or None
        """
        if not isinstance(img_list, list):
            img_list = [img_list]

        if len(img_list) == 0:
            return []

        # Store original sizes for each image
        original_sizes = [(img.shape[0], img.shape[1]) for img in img_list]

        # Preprocess all images
        preprocessed_data = []
        for img in img_list:
            data = {"image": img}
            valid = True
            for op in self.preprocess_ops:
                data = op(data)
                if data is None:
                    valid = False
                    break

            if valid:
                preprocessed_data.append(data)
            else:
                preprocessed_data.append(None)

        # Initialize results
        results = [None] * len(img_list)

        # Debug: Print strategy being used
        print(
            f"🔍 [BATCH DEBUG] Strategy: {self.batch_strategy}, Processing {len(img_list)} images"
        )

        # Choose batching strategy
        if self.batch_strategy == "padded":
            # Padded strategy: pad all to max size and process together
            print(f"📦 [BATCH DEBUG] Using PADDED batching")
            results = self._batch_detect_padded(
                preprocessed_data, original_sizes, results
            )
        else:
            # Dynamic strategy: group by size and process each group
            print(f"🔄 [BATCH DEBUG] Using DYNAMIC batching")
            results = self._batch_detect_dynamic(
                preprocessed_data, original_sizes, results
            )

        return results

    def _batch_detect_dynamic(self, preprocessed_data, original_sizes, results):
        """Dynamic batching: group images by size."""
        # Group valid images by their preprocessed size for batching
        size_groups = {}  # {(h, w): [(idx, data), ...]}

        for idx, data in enumerate(preprocessed_data):
            if data is not None:
                img_tensor = torch.from_numpy(data["image"]).float()
                size_key = tuple(img_tensor.shape)  # (C, H, W)

                if size_key not in size_groups:
                    size_groups[size_key] = []

                size_groups[size_key].append((idx, data, img_tensor))

        print(f"   ↳ Grouped into {len(size_groups)} size groups:")
        for size_key, items in size_groups.items():
            print(f"     • Size {size_key}: {len(items)} images")

        # Process each size group as a batch
        for batch_idx, (size_key, group_items) in enumerate(size_groups.items()):
            if len(group_items) == 0:
                continue

            # Extract data for this size group
            group_indices = [item[0] for item in group_items]
            group_tensors = [item[2] for item in group_items]
            group_shapes = [item[1]["shape"] for item in group_items]

            # Stack tensors (now they're all the same size)
            batch_tensor = torch.stack(group_tensors).to(self.device)
            shape_list = np.array(group_shapes).astype("float32")

            print(
                f"   ↳ Batch {batch_idx + 1}: Processing {len(group_tensors)} images of size {size_key} -> tensor shape: {batch_tensor.shape}"
            )

            # Inference
            preds = self.inference(batch_tensor)

            # Postprocess each result
            post_results = self.postprocess(preds, shape_list)

            # Map results back and scale to original sizes
            for result_idx, img_idx in enumerate(group_indices):
                boxes = post_results[result_idx]["points"]

                if boxes is not None and len(boxes) > 0:
                    ori_h, ori_w = original_sizes[img_idx]
                    preprocessed_shape = group_shapes[result_idx]

                    ratio_h = ori_h / preprocessed_shape[0]
                    ratio_w = ori_w / preprocessed_shape[1]
                    boxes = boxes * [ratio_w, ratio_h]

                results[img_idx] = boxes

        return results

    def _batch_detect_padded(self, preprocessed_data, original_sizes, results):
        """Padded batching: pad all images to max size and process together."""
        # Collect valid images
        valid_items = []
        for idx, data in enumerate(preprocessed_data):
            if data is not None:
                img_tensor = torch.from_numpy(data["image"]).float()
                valid_items.append((idx, data, img_tensor))

        if len(valid_items) == 0:
            return results

        # Find max dimensions
        max_c = max(item[2].shape[0] for item in valid_items)
        max_h = max(item[2].shape[1] for item in valid_items)
        max_w = max(item[2].shape[2] for item in valid_items)

        print(
            f"   ↳ Padding all {len(valid_items)} images to max size: ({max_c}, {max_h}, {max_w})"
        )

        # Show individual sizes before padding
        sizes_before = [item[2].shape for item in valid_items]
        print(f"   ↳ Original sizes: {sizes_before}")

        # Pad all tensors to max size
        padded_tensors = []
        valid_indices = []
        valid_shapes = []

        for idx, data, tensor in valid_items:
            c, h, w = tensor.shape

            # Create padded tensor
            padded = torch.zeros((max_c, max_h, max_w), dtype=tensor.dtype)
            padded[:c, :h, :w] = tensor

            padded_tensors.append(padded)
            valid_indices.append(idx)
            valid_shapes.append(data["shape"])

        # Stack all padded tensors
        batch_tensor = torch.stack(padded_tensors).to(self.device)
        shape_list = np.array(valid_shapes).astype("float32")

        print(
            f"   ↳ Processing single batch of {len(padded_tensors)} images -> tensor shape: {batch_tensor.shape}"
        )

        # Inference
        preds = self.inference(batch_tensor)

        # Postprocess each result
        post_results = self.postprocess(preds, shape_list)

        # Map results back and scale to original sizes
        for result_idx, img_idx in enumerate(valid_indices):
            boxes = post_results[result_idx]["points"]

            if boxes is not None and len(boxes) > 0:
                ori_h, ori_w = original_sizes[img_idx]
                preprocessed_shape = valid_shapes[result_idx]

                ratio_h = ori_h / preprocessed_shape[0]
                ratio_w = ori_w / preprocessed_shape[1]
                boxes = boxes * [ratio_w, ratio_h]

            results[img_idx] = boxes

        return results


class TextRecognizer(BaseOCR):
    """Text recognition model."""

    def __init__(
        self,
        config,
        char_dict_path,
        device="cuda",
        rec_image_shape=None,
        batch_size=None,
        use_space_char=None,
    ):
        """
        Args:
            config: Recognition model config
            char_dict_path: Path to character dictionary file
            device: 'cuda' or 'cpu'
            rec_image_shape: Target shape for input images (C, H, W) (default: (3, 48, 320) or from config_params)
            batch_size: Batch size for recognition (default: 6 or from config_params)
            use_space_char: Whether to use space character (default: True or from config_params)
        """
        super().__init__(config, device)

        # Use config_params if available, otherwise use defaults
        if USE_CONFIG and OCRConfig is not None:
            self.rec_image_shape = (
                rec_image_shape
                if rec_image_shape is not None
                else OCRConfig.REC_IMAGE_SHAPE
            )
            self.batch_size = (
                batch_size if batch_size is not None else OCRConfig.REC_BATCH_SIZE
            )
            use_space = (
                use_space_char
                if use_space_char is not None
                else OCRConfig.REC_USE_SPACE_CHAR
            )
            preproc_params = OCRConfig.get_recognition_preprocessing_params()
        else:
            # Use hardcoded defaults when config_params is not available
            self.rec_image_shape = (
                rec_image_shape if rec_image_shape is not None else (3, 48, 320)
            )
            self.batch_size = batch_size if batch_size is not None else 6
            use_space = use_space_char if use_space_char is not None else True
            preproc_params = {
                "scale": 1.0 / 255.0,
                "mean": [0.5, 0.5, 0.5],
                "std": [0.5, 0.5, 0.5],
            }

        self.out_channels = None  # Will be set when loading weights

        # Setup preprocessing
        self.preprocess_ops = [
            NormalizeImage(
                scale=preproc_params["scale"],
                mean=preproc_params["mean"],
                std=preproc_params["std"],
                order="hwc",
            ),
            ToCHWImage(),
        ]

        # Setup postprocessing
        self.postprocess = CTCLabelDecode(
            character_dict_path=char_dict_path, use_space_char=use_space
        )

    def _get_out_channels_from_weights(self, weights):
        """
        Extract output channels from loaded weights.
        This should match the character dictionary size.
        """
        # Check the last layer's weight dimensions
        last_key = list(weights.keys())[-1]
        last_weight = weights[last_key]

        if last_key.endswith(".weight") and len(last_weight.shape) == 2:
            # Linear layer: shape is [out_channels, in_channels]
            out_channels = last_weight.shape[0]
        else:
            # Other layer types
            out_channels = last_weight.shape[0]

        return out_channels

    def load_weights(self, weights_path):
        """Load pretrained weights and build model with correct output channels."""
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Weights file not found: {weights_path}")

        # Load weights first
        state_dict = torch.load(
            weights_path, map_location=self.device, weights_only=True
        )

        # Extract out_channels from weights
        self.out_channels = self._get_out_channels_from_weights(state_dict)

        # Build model with correct out_channels
        self.build_model(out_channels=self.out_channels)

        # Load the weights
        self.model.load_state_dict(state_dict)
        print(f"Loaded weights from: {weights_path}")
        print(f"Model output channels: {self.out_channels}")

    def resize_norm_img(self, img):
        """Resize and normalize image for recognition."""
        imgC, imgH, imgW = self.rec_image_shape
        h, w = img.shape[:2]

        # Calculate resize ratio
        ratio = w / float(h)
        if math.ceil(imgH * ratio) > imgW:
            resized_w = imgW
        else:
            resized_w = int(math.ceil(imgH * ratio))

        # Resize
        resized_img = cv2.resize(img, (resized_w, imgH))

        # Normalize
        data = {"image": resized_img}
        for op in self.preprocess_ops:
            data = op(data)

        # Pad to target width
        resized_img = data["image"]
        padding_img = np.zeros((imgC, imgH, imgW), dtype=np.float32)
        padding_img[:, :, :resized_w] = resized_img

        return padding_img

    def __call__(self, img_list):
        """
        Recognize text in cropped images.

        Args:
            img_list: List of cropped text images (numpy arrays, BGR format)

        Returns:
            results: List of (text, confidence) tuples
        """
        if not isinstance(img_list, list):
            img_list = [img_list]

        # Batch preprocessing
        img_num = len(img_list)
        width_list = []

        for img in img_list:
            width_list.append(img.shape[1] / float(img.shape[0]))

        # Sort by width
        indices = np.argsort(np.array(width_list))

        # Process in batches
        rec_res = [["", 0.0]] * img_num
        batch_num = self.batch_size  # Use configured batch size

        for beg_img_no in range(0, img_num, batch_num):
            end_img_no = min(img_num, beg_img_no + batch_num)
            norm_img_batch = []

            for ino in range(beg_img_no, end_img_no):
                norm_img = self.resize_norm_img(img_list[indices[ino]])
                norm_img_batch.append(norm_img)

            norm_img_batch = np.array(norm_img_batch)
            norm_img_batch = torch.from_numpy(norm_img_batch).float().to(self.device)

            # Inference
            preds = self.inference(norm_img_batch)

            # Postprocess
            rec_result = self.postprocess(preds)

            for rno in range(len(rec_result)):
                rec_res[indices[beg_img_no + rno]] = rec_result[rno]

        return rec_res


class SimplePaddleOCR:
    """Main OCR class combining detection and recognition."""

    def __init__(
        self,
        det_model_path,
        rec_model_path,
        char_dict_path,
        config_path="config.yaml",
        device="cuda",
        quality_config=None,
        batch_size=None,
        # Explicit detection parameters (take precedence over quality_config)
        det_limit_side_len=None,
        det_limit_type=None,
        det_thresh=None,
        det_box_thresh=None,
        det_max_candidates=None,
        det_unclip_ratio=None,
        det_use_dilation=None,
        det_score_mode=None,
        det_min_size=None,
        det_batch_strategy="dynamic",
        # Explicit recognition parameters
        rec_image_shape=None,
        rec_use_space_char=None,
    ):
        """
        Args:
            det_model_path: Path to detection .pth file
            rec_model_path: Path to recognition .pth file
            char_dict_path: Path to character dictionary
            config_path: Path to architecture config YAML
            device: 'cuda' or 'cpu'
            quality_config: Optional config class (e.g., HighQualityConfig, FastConfig)
                          If provided, applies this config before initializing models
            batch_size: Batch size for recognition (default: 6 or from config_params)
            det_limit_side_len: Detection image resize limit (default: from config_params)
            det_limit_type: 'max' or 'min' (default: from config_params)
            det_thresh: Binary threshold for detection (default: from config_params)
            det_box_thresh: Box confidence threshold (default: from config_params)
            det_max_candidates: Max detection candidates (default: from config_params)
            det_unclip_ratio: Box expansion ratio (default: from config_params)
            det_use_dilation: Whether to use dilation (default: from config_params)
            det_score_mode: 'fast' or 'slow' (default: from config_params)
            det_min_size: Minimum box size in pixels (default: from config_params)
            rec_image_shape: Recognition image shape (C, H, W) (default: from config_params)
            rec_use_space_char: Whether to recognize spaces (default: from config_params)
        """
        # Apply quality config if provided
        if quality_config is not None:
            if hasattr(quality_config, "apply"):
                quality_config.apply()
            else:
                # Fallback: manually copy attributes
                if USE_CONFIG and OCRConfig is not None:
                    for attr in dir(quality_config):
                        if attr.isupper() and not attr.startswith("_"):
                            setattr(OCRConfig, attr, getattr(quality_config, attr))

        self.device = device

        # Load configs
        with open(config_path, "r") as f:
            configs = yaml.safe_load(f)

        # Extract model names from paths
        det_name = Path(det_model_path).stem
        rec_name = Path(rec_model_path).stem

        if det_name not in configs:
            raise ValueError(f"Config for '{det_name}' not found in {config_path}")
        if rec_name not in configs:
            raise ValueError(f"Config for '{rec_name}' not found in {config_path}")

        # Initialize detector with explicit parameters
        self.detector = TextDetector(
            configs[det_name],
            device=device,
            det_limit_side_len=det_limit_side_len,
            det_limit_type=det_limit_type,
            thresh=det_thresh,
            box_thresh=det_box_thresh,
            max_candidates=det_max_candidates,
            unclip_ratio=det_unclip_ratio,
            use_dilation=det_use_dilation,
            score_mode=det_score_mode,
            min_size=det_min_size,
            batch_strategy=det_batch_strategy,
        )
        self.detector.load_weights(det_model_path)

        # Initialize recognizer with explicit parameters
        self.recognizer = TextRecognizer(
            configs[rec_name],
            char_dict_path,
            device=device,
            batch_size=batch_size,
            rec_image_shape=rec_image_shape,
            use_space_char=rec_use_space_char,
        )
        self.recognizer.load_weights(rec_model_path)

    def detect(self, img):
        """Detect text boxes only."""
        return self.detector(img)

    def batch_detect(self, img_list):
        """
        Batch detect text boxes in multiple images.

        Args:
            img_list: List of images (numpy arrays, BGR format)

        Returns:
            List of boxes for each image
        """
        return self.detector.batch_detect(img_list)

    def recognize(self, img_list):
        """Recognize text from cropped images only."""
        return self.recognizer(img_list)

    def ocr(self, img, det=True, rec=True):
        """
        Run full OCR pipeline.

        Args:
            img: Input image (numpy array, BGR format) or path to image
            det: Whether to run detection
            rec: Whether to run recognition

        Returns:
            results: List of [(box, (text, confidence)), ...]
        """
        # Load image if path is provided
        if isinstance(img, str):
            img = cv2.imread(img)

        if not det and not rec:
            return []

        # Detection only
        if det and not rec:
            boxes = self.detector(img)
            return boxes

        # Recognition only (assume img is already cropped)
        if not det and rec:
            if not isinstance(img, list):
                img = [img]
            rec_res = self.recognizer(img)
            return rec_res

        # Full OCR pipeline
        boxes = self.detector(img)
        if boxes is None or len(boxes) == 0:
            return []

        # Crop text regions
        img_crop_list = []
        for box in boxes:
            img_crop = self._get_rotate_crop_image(img, box)
            img_crop_list.append(img_crop)

        # Recognize
        rec_res = self.recognizer(img_crop_list)

        # Combine results
        results = []
        for box, (text, conf) in zip(boxes, rec_res):
            results.append((box.tolist(), (text, conf)))

        return results

    def batch_ocr(self, img_list):
        """
        Run full OCR pipeline on multiple images with batched detection and recognition.

        Args:
            img_list: List of input images (numpy arrays, BGR format)

        Returns:
            List of OCR results for each image, where each result is:
            [(box, (text, confidence)), ...]
        """
        if not isinstance(img_list, list):
            img_list = [img_list]

        if len(img_list) == 0:
            return []

        # Batch detect on all images
        all_boxes_per_image = self.detector.batch_detect(img_list)

        # Collect all crops from all images for batch recognition
        all_crops = []
        crop_to_image_map = []  # Track which crop belongs to which image

        for img_idx, (img, boxes) in enumerate(zip(img_list, all_boxes_per_image)):
            if boxes is None or len(boxes) == 0:
                continue

            for box in boxes:
                crop = self._get_rotate_crop_image(img, box)
                all_crops.append(crop)
                crop_to_image_map.append((img_idx, box))

        # Batch recognize all crops
        if len(all_crops) > 0:
            all_rec_results = self.recognizer(all_crops)
        else:
            all_rec_results = []

        # Map results back to images
        results_per_image = [[] for _ in range(len(img_list))]

        for (img_idx, box), (text, conf) in zip(crop_to_image_map, all_rec_results):
            results_per_image[img_idx].append((box.tolist(), (text, conf)))

        return results_per_image

    def _get_rotate_crop_image(self, img, points):
        """Crop rotated rectangle from image."""
        points = np.array(points).astype(np.float32)
        img_crop_width = int(
            max(
                np.linalg.norm(points[0] - points[1]),
                np.linalg.norm(points[2] - points[3]),
            )
        )
        img_crop_height = int(
            max(
                np.linalg.norm(points[0] - points[3]),
                np.linalg.norm(points[1] - points[2]),
            )
        )
        pts_std = np.float32(
            [
                [0, 0],
                [img_crop_width, 0],
                [img_crop_width, img_crop_height],
                [0, img_crop_height],
            ]
        )
        M = cv2.getPerspectiveTransform(points, pts_std)
        dst_img = cv2.warpPerspective(
            img,
            M,
            (img_crop_width, img_crop_height),
            borderMode=cv2.BORDER_REPLICATE,
            flags=cv2.INTER_CUBIC,
        )
        return dst_img


# Alias for backward compatibility
PaddleOCR = SimplePaddleOCR

__all__ = ["SimplePaddleOCR", "PaddleOCR", "TextDetector", "TextRecognizer", "BaseOCR"]
