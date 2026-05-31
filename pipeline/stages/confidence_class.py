"""
Confidence scoring module.

Computes model-based confidence from raw LLM response logprobs using the
XGBoost artifact bundled under models/confidence.
The returned value is a percentage + class string:
    confidence = 100 * (1 - p_error)
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
try:
    import tomllib
except Exception:  # pragma: no cover
    tomllib = None

try:
    import xgboost as xgb
except Exception:  # pragma: no cover
    xgb = None


STRUCTURAL_CHARS = set('{}[]:,"')
DEFAULT_MODEL_FILE_JSON = "confidence_error_xgb_model.json"
DEFAULT_MODEL_FILE_UBJ = "confidence_error_xgb_model.ubj"
DEFAULT_METADATA_FILE = "confidence_error_xgb_metadata.json"
DEFAULT_ERROR_THRESHOLD = 0.4353
DEFAULT_ARTIFACTS_SUBDIR = ("models", "confidence")
DEFAULT_THRESHOLD_CONFIG_FILE = "confidence_threshold.toml"
DEFAULT_THRESHOLD_CONFIG_SECTION = "xgboost_labeling"
DEFAULT_THRESHOLD_CONFIG_KEY = "error_threshold"


def _safe_float(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _mean(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return sum(values) / len(values)


class ConfidenceClassifier:
    """
    Computes confidence percentage from raw LLM response.

    Output semantics:
    - "<NN.NN>% - correct|error": Percentage confidence with class label.
      Label is "error" when p_error > configured threshold (default: 0.4353),
      else "correct".
    - "unknown": Returned whenever features/model/prediction are unavailable.
    """

    _cached_model = None
    _cached_metadata: Optional[Dict[str, Any]] = None
    _cached_feature_columns: Optional[List[str]] = None
    _cached_model_path: Optional[Path] = None
    _cached_artifacts_dir: Optional[Path] = None
    _cached_error_threshold: Optional[float] = None
    _cached_threshold_config_path: Optional[Path] = None
    _cached_threshold_mtime: Optional[float] = None

    def __init__(
        self,
        artifacts_dir: Optional[Path] = None,
        threshold_config_path: Optional[Path] = None,
    ):
        repo_root = Path(__file__).resolve().parents[2]
        if artifacts_dir is None:
            artifacts_dir = repo_root.joinpath(*DEFAULT_ARTIFACTS_SUBDIR)
        if threshold_config_path is None:
            threshold_config_path = repo_root / DEFAULT_THRESHOLD_CONFIG_FILE
        self.artifacts_dir = Path(artifacts_dir)
        self.threshold_config_path = Path(threshold_config_path)

    def classify(self, response_data: Dict[str, Any]) -> str:
        """
        Score confidence from raw LLM response data.

        Args:
            response_data: Raw LLM API JSON response.

        Returns:
            str: Confidence string (for example, "87.42% - correct") or "unknown".
        """
        try:
            if not isinstance(response_data, dict):
                return "unknown"

            if not self._ensure_model_loaded():
                return "unknown"

            features = self._extract_features(response_data)
            if not features:
                return "unknown"

            vector = self._build_feature_vector(features)
            if vector is None:
                return "unknown"

            model = ConfidenceClassifier._cached_model
            probs = model.predict_proba(np.array([vector], dtype=float))
            if probs.ndim != 2 or probs.shape[1] < 2:
                return "unknown"

            p_error = float(probs[0, 1])
            if not math.isfinite(p_error):
                return "unknown"

            p_conf = max(0.0, min(100.0, (1.0 - p_error) * 100.0))
            error_threshold = self._get_error_threshold()
            label = "error" if p_error > error_threshold else "correct"
            return f"{p_conf:.2f}% - {label}"
        except Exception:
            return "unknown"

    def _get_error_threshold(self) -> float:
        config_path = self.threshold_config_path.resolve()
        try:
            current_mtime = config_path.stat().st_mtime
        except OSError:
            current_mtime = None

        if (
            ConfidenceClassifier._cached_threshold_config_path == config_path
            and ConfidenceClassifier._cached_error_threshold is not None
            and current_mtime is not None
            and ConfidenceClassifier._cached_threshold_mtime == current_mtime
        ):
            return ConfidenceClassifier._cached_error_threshold

        threshold = self._load_error_threshold_from_config(config_path)
        ConfidenceClassifier._cached_error_threshold = threshold
        ConfidenceClassifier._cached_threshold_config_path = config_path
        ConfidenceClassifier._cached_threshold_mtime = current_mtime
        return threshold

    def _load_error_threshold_from_config(self, config_path: Path) -> float:
        if not config_path.exists():
            return DEFAULT_ERROR_THRESHOLD

        try:
            raw_text = config_path.read_text(encoding="utf-8")
        except Exception:
            return DEFAULT_ERROR_THRESHOLD

        value = None
        if tomllib is not None:
            try:
                raw_config = tomllib.loads(raw_text)
            except Exception:
                raw_config = None

            if isinstance(raw_config, dict):
                section = raw_config.get(DEFAULT_THRESHOLD_CONFIG_SECTION)
                if isinstance(section, dict):
                    value = section.get(DEFAULT_THRESHOLD_CONFIG_KEY)
                if value is None:
                    value = raw_config.get(DEFAULT_THRESHOLD_CONFIG_KEY)

        # Minimal fallback parser for runtimes without tomllib.
        if value is None:
            in_target_section = False
            for raw_line in raw_text.splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("[") and line.endswith("]"):
                    section_name = line[1:-1].strip()
                    in_target_section = section_name == DEFAULT_THRESHOLD_CONFIG_SECTION
                    continue
                if "=" not in line:
                    continue
                key, raw_value = line.split("=", 1)
                if key.strip() != DEFAULT_THRESHOLD_CONFIG_KEY:
                    continue
                if in_target_section or "[" not in raw_text:
                    value = raw_value.split("#", 1)[0].strip().strip('"').strip("'")
                    break

        threshold = _safe_float(value)
        if threshold is None and isinstance(value, str):
            try:
                threshold = float(value)
            except ValueError:
                threshold = None
        if threshold is None or not math.isfinite(threshold):
            return DEFAULT_ERROR_THRESHOLD
        if threshold < 0.0 or threshold > 1.0:
            return DEFAULT_ERROR_THRESHOLD
        return threshold

    def _ensure_model_loaded(self) -> bool:
        if xgb is None:
            return False

        artifacts_dir = self.artifacts_dir.resolve()
        if (
            ConfidenceClassifier._cached_model is not None
            and ConfidenceClassifier._cached_feature_columns is not None
            and ConfidenceClassifier._cached_artifacts_dir == artifacts_dir
        ):
            return True

        metadata_path = artifacts_dir / DEFAULT_METADATA_FILE
        if not metadata_path.exists():
            return False

        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except Exception:
            return False

        feature_columns = metadata.get("feature_columns")
        if not isinstance(feature_columns, list) or not feature_columns:
            return False

        model_candidates: List[Path] = []
        model_file = metadata.get("model_file")
        if isinstance(model_file, str) and model_file.strip():
            model_candidates.append(artifacts_dir / model_file)
        model_candidates.append(artifacts_dir / DEFAULT_MODEL_FILE_UBJ)
        model_candidates.append(artifacts_dir / DEFAULT_MODEL_FILE_JSON)

        seen = set()
        unique_candidates: List[Path] = []
        for candidate in model_candidates:
            candidate = candidate.resolve()
            if candidate in seen:
                continue
            seen.add(candidate)
            unique_candidates.append(candidate)

        for model_path in unique_candidates:
            if not model_path.exists():
                continue
            try:
                model = xgb.XGBClassifier()
                model.load_model(str(model_path))

                ConfidenceClassifier._cached_model = model
                ConfidenceClassifier._cached_metadata = metadata
                ConfidenceClassifier._cached_feature_columns = feature_columns
                ConfidenceClassifier._cached_model_path = model_path
                ConfidenceClassifier._cached_artifacts_dir = artifacts_dir
                return True
            except Exception:
                continue

        return False

    def _build_feature_vector(self, features: Dict[str, Any]) -> Optional[List[float]]:
        feature_columns = ConfidenceClassifier._cached_feature_columns
        if not feature_columns:
            return None

        vector: List[float] = []
        for column in feature_columns:
            value = _safe_float(features.get(column))
            if value is None or not math.isfinite(value):
                return None
            vector.append(value)
        return vector

    def _extract_features(self, response_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        result_text, token_rows = self._extract_result_and_token_rows(response_data)
        if not token_rows:
            return None

        token_texts = [row[0] for row in token_rows]
        categories = self._categorize_tokens(token_texts)

        top1_logprobs: List[float] = []
        value_logprobs: List[float] = []
        structure_logprobs: List[float] = []
        min_p: Optional[float] = None
        min_prob_delta: Optional[float] = None
        max_top2: Optional[float] = None

        for idx, row in enumerate(token_rows):
            lp1 = row[1]
            lp2 = row[2]
            if lp1 is None:
                continue

            top1_logprobs.append(lp1)

            category = categories[idx] if idx < len(categories) else "value"
            if category == "structure":
                structure_logprobs.append(lp1)
            elif category == "value":
                value_logprobs.append(lp1)

            p1 = math.exp(lp1)
            if min_p is None or p1 < min_p:
                min_p = p1

            if lp2 is not None:
                p2 = math.exp(lp2)
                delta = p1 - p2
                if min_prob_delta is None or delta < min_prob_delta:
                    min_prob_delta = delta
                if max_top2 is None or p2 > max_top2:
                    max_top2 = p2

        avg_logprob_seq = _mean(top1_logprobs)
        avg_logprob_value = _mean(value_logprobs)
        avg_logprob_structure = _mean(structure_logprobs)

        return {
            "min_p": min_p,
            "min_prob_delta": min_prob_delta,
            "avg_p_seq": math.exp(avg_logprob_seq) if avg_logprob_seq is not None else None,
            "avg_logprob_seq": avg_logprob_seq,
            "avg_logprob_value": avg_logprob_value,
            "avg_p_structure": (
                math.exp(avg_logprob_structure)
                if avg_logprob_structure is not None
                else None
            ),
            "max_top2": max_top2,
            "avg_p_value": (
                math.exp(avg_logprob_value) if avg_logprob_value is not None else None
            ),
            "valid_json": int(self._strict_valid_json(result_text)),
        }

    def _extract_result_and_token_rows(
        self, response_data: Dict[str, Any]
    ) -> tuple[str, List[List[Optional[float]]]]:
        choices = response_data.get("choices")
        if not isinstance(choices, list) or not choices:
            return "", []

        first_choice = choices[0] if isinstance(choices[0], dict) else {}
        message = first_choice.get("message", {})
        if not isinstance(message, dict):
            message = {}

        result_text = message.get("content", "")
        if not isinstance(result_text, str):
            result_text = ""

        logprobs = first_choice.get("logprobs", {})
        if not isinstance(logprobs, dict):
            return result_text, []

        content_logprobs = logprobs.get("content", [])
        if not isinstance(content_logprobs, list):
            return result_text, []

        rows: List[List[Optional[float]]] = []
        for token_data in content_logprobs:
            if not isinstance(token_data, dict):
                continue

            token = token_data.get("token")
            token_text = token if isinstance(token, str) else ""
            lp1 = _safe_float(token_data.get("logprob"))

            lp2 = None
            top_logprobs = token_data.get("top_logprobs")
            if isinstance(top_logprobs, list) and len(top_logprobs) >= 2:
                second = top_logprobs[1]
                if isinstance(second, dict):
                    lp2 = _safe_float(second.get("logprob"))

            rows.append([token_text, lp1, lp2])

        return result_text, rows

    def _strict_valid_json(self, result_text: str) -> bool:
        if not isinstance(result_text, str):
            return False
        try:
            json.loads(result_text)
            return True
        except json.JSONDecodeError:
            return False

    def _categorize_tokens(self, token_texts: List[str]) -> List[str]:
        categories: List[str] = []
        stack: List[Dict[str, Any]] = []

        for token in token_texts:
            if self._is_structure_token(token):
                categories.append("structure")
                for event in self._structural_events(token):
                    if event == "{":
                        stack.append({"type": "object", "expecting_key": True})
                    elif event == "[":
                        stack.append({"type": "array"})
                    elif event == ":":
                        if stack and stack[-1].get("type") == "object":
                            stack[-1]["expecting_key"] = False
                    elif event == ",":
                        if stack and stack[-1].get("type") == "object":
                            stack[-1]["expecting_key"] = True
                    elif event == "}":
                        if stack and stack[-1].get("type") == "object":
                            stack.pop()
                    elif event == "]":
                        if stack and stack[-1].get("type") == "array":
                            stack.pop()
                continue

            if stack and stack[-1].get("type") == "object" and stack[-1].get(
                "expecting_key"
            ):
                categories.append("key")
            else:
                categories.append("value")

        return categories

    def _is_structure_token(self, token: str) -> bool:
        return any(ch in STRUCTURAL_CHARS for ch in token)

    def _structural_events(self, token: str) -> List[str]:
        return [ch for ch in token if ch in STRUCTURAL_CHARS]

    def get_stats(self, response_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Return extracted model features for debugging.
        """
        features = self._extract_features(response_data)
        if not features:
            return {"error": "No valid features available"}
        return features


def classify_confidence(response_data: Dict[str, Any]) -> str:
    """
    Convenience function to score confidence from a raw LLM response.

    Returns:
        str: Confidence string (for example, "87.42% - correct") or "unknown".
    """
    classifier = ConfidenceClassifier()
    return classifier.classify(response_data)
