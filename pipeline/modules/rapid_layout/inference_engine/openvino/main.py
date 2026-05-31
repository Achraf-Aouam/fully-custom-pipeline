# -*- encoding: utf-8 -*-
# @Author: SWHL
# @Contact: liekkaskono@163.com
import traceback
from pathlib import Path
from typing import Any, List

import numpy as np
from omegaconf import DictConfig, OmegaConf

try: 
    from openvino.runtime import Core, InferRequest
except ImportError:
    raise ImportError(
        "OpenVINO is not installed. Please install it using: pip install openvino"
    )

from ...model_handler.utils import ModelProcessor
from ...utils.logger import Logger
from ...utils.typings import RapidLayoutInput
from ..base import InferSession


class OpenVINOInferSession(InferSession):
    def __init__(self, cfg: RapidLayoutInput):
        self.logger = Logger(logger_name=__name__).get_log()

        if cfg.model_dir_or_path is None:
            model_path = ModelProcessor.get_model_path(cfg.model_type)
        else:
            model_path = Path(cfg.model_dir_or_path)

        self._verify_model(model_path)
        self.logger.info(f"Using {model_path}")

        # Load labels for this model type
        self._load_labels(cfg.model_type.value)

        engine_cfg = self.update_params(
            self.engine_cfg[cfg.engine_type.value], cfg.engine_cfg
        )

        # Initialize OpenVINO Core
        self.core = Core()

        # Set threading options if specified
        if engine_cfg.get("num_threads", -1) > 0:
            self.core.set_property(
                "CPU", {"CPU_THREADS_NUM": str(engine_cfg["num_threads"])}
            )

        if engine_cfg.get("inference_num_threads", -1) > 0:
            self.core.set_property(
                "CPU",
                {"INFERENCE_NUM_THREADS": str(engine_cfg["inference_num_threads"])},
            )

        # Read and compile the model
        self.logger.info(f"Reading model from {model_path}")
        model = self.core.read_model(model=str(model_path))

        # Set cache directory if specified
        cache_dir = engine_cfg.get("cache_dir")
        if cache_dir:
            self.core.set_property({"CACHE_DIR": str(cache_dir)})

        # Get device (CPU, GPU, AUTO, etc.)
        device = engine_cfg.get("device", "CPU")
        self.logger.info(f"Compiling model for device: {device}")

        # Compile the model
        config = {}
        if engine_cfg.get("enable_dynamic", True):
            config["PERFORMANCE_HINT"] = "LATENCY"

        self.compiled_model = self.core.compile_model(
            model=model, device_name=device, config=config
        )

        # Get input and output information
        self.infer_request = self.compiled_model.create_infer_request()
        self._input_names = [input.any_name for input in model.inputs]
        self._output_names = [output.any_name for output in model.outputs]

        self.logger.info(f"Model compiled successfully on {device}")
        self.logger.info(f"Input names: {self._input_names}")
        self.logger.info(f"Output names: {self._output_names}")

    def _load_labels(self, model_type: str):
        """Load labels from configuration file"""
        labels_path = self.cur_dir / "configs" / "model_labels.yaml"
        if labels_path.exists():
            labels_cfg = OmegaConf.load(labels_path)
            if model_type in labels_cfg:
                self._labels = list(labels_cfg[model_type])
                self.logger.info(f"Loaded {len(self._labels)} labels for {model_type}")
            else:
                self.logger.warning(f"No labels found for {model_type}, using empty list")
                self._labels = []
        else:
            self.logger.warning(f"Labels file not found at {labels_path}")
            self._labels = []

    def __call__(self, input_content: np.ndarray) -> Any:
        try:
            # Prepare input dictionary
            input_dict = {self._input_names[0]: input_content}

            # Run inference
            results = self.infer_request.infer(input_dict)

            # Convert results to list format (similar to ONNX Runtime)
            output_list = [results[name] for name in self._output_names]

            return output_list
        except Exception as e:
            error_info = traceback.format_exc()
            raise OpenVINOError(error_info) from e

    def get_input_names(self) -> List[str]:
        return self._input_names

    def get_output_names(self) -> List[str]:
        return self._output_names

    @property
    def characters(self):
        return self.get_character_list()

    def get_character_list(self, key: str = "character") -> List[str]:
        # OpenVINO models don't have built-in metadata like ONNX
        # Return labels loaded from configuration file
        return self._labels

    def have_key(self, key: str = "character") -> bool:
        # OpenVINO models don't have built-in metadata like ONNX
        # But we loaded labels from config, so return True if we have labels
        return len(self._labels) > 0


class OpenVINOError(Exception):
    pass
