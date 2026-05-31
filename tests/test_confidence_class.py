import copy
import importlib.util
import json
import re
from pathlib import Path


def _load_module():
    module_path = Path("pipeline/stages/confidence_class.py").resolve()
    spec = importlib.util.spec_from_file_location("confidence_class", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Failed to load confidence_class module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_sample_raw_response():
    src_path = Path(
        "experiments/confidence_v2/data/initial_dataset_raw_responses.json"
    ).resolve()
    payload = json.loads(src_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload:
        raise RuntimeError("Sample raw responses JSON is empty")
    first = payload[0]
    if not isinstance(first, dict) or not isinstance(first.get("raw_response"), dict):
        raise RuntimeError("Invalid sample raw response entry")
    return first["raw_response"]


def test_classify_confidence_returns_percentage_string():
    mod = _load_module()
    raw_response = _load_sample_raw_response()

    result = mod.classify_confidence(raw_response)
    assert re.match(r"^\d{1,3}\.\d{2}% - (correct|error)$", result), result

    numeric = float(result.split("% - ", 1)[0])
    assert 0.0 <= numeric <= 100.0


def test_classify_confidence_unknown_when_no_logprobs():
    mod = _load_module()
    raw_response = {"choices": [{"message": {"content": '{"a":"b"}'}}]}

    result = mod.classify_confidence(raw_response)
    assert result == "unknown"


def test_classify_confidence_unknown_when_model_missing():
    mod = _load_module()
    raw_response = _load_sample_raw_response()
    classifier = mod.ConfidenceClassifier(artifacts_dir=Path("missing_artifacts_dir"))

    result = classifier.classify(raw_response)
    assert result == "unknown"


def test_classify_confidence_with_partial_top2_logprobs():
    mod = _load_module()
    raw_response = copy.deepcopy(_load_sample_raw_response())
    content = raw_response["choices"][0]["logprobs"]["content"]

    # Remove top-2 alternatives for one token only; other tokens stay intact.
    if isinstance(content, list) and content:
        top = content[0].get("top_logprobs")
        if isinstance(top, list) and top:
            content[0]["top_logprobs"] = [top[0]]

    result = mod.classify_confidence(raw_response)
    assert re.match(r"^\d{1,3}\.\d{2}% - (correct|error)$", result), result


def test_classify_confidence_with_invalid_json_content():
    mod = _load_module()
    raw_response = copy.deepcopy(_load_sample_raw_response())
    raw_response["choices"][0]["message"]["content"] = '{"broken_json":'

    result = mod.classify_confidence(raw_response)
    assert re.match(r"^\d{1,3}\.\d{2}% - (correct|error)$", result), result


def test_key_info_confidence_remains_string_shape():
    mod = _load_module()
    raw_response = _load_sample_raw_response()
    key_info = {"field": "value"}

    key_info["confidence"] = mod.classify_confidence(raw_response)

    assert "confidence" in key_info
    assert isinstance(key_info["confidence"], str)


def test_error_threshold_loaded_from_toml(tmp_path):
    mod = _load_module()
    config_path = tmp_path / "confidence_threshold.toml"
    config_path.write_text(
        "[xgboost_labeling]\nerror_threshold = 0.40\n", encoding="utf-8"
    )

    classifier = mod.ConfidenceClassifier(
        artifacts_dir=Path("missing_artifacts_dir"), threshold_config_path=config_path
    )
    assert classifier._get_error_threshold() == 0.40


def test_error_threshold_defaults_when_toml_invalid(tmp_path):
    mod = _load_module()
    config_path = tmp_path / "confidence_threshold.toml"
    config_path.write_text(
        "[xgboost_labeling]\nerror_threshold = 40\n", encoding="utf-8"
    )

    classifier = mod.ConfidenceClassifier(
        artifacts_dir=Path("missing_artifacts_dir"), threshold_config_path=config_path
    )
    assert classifier._get_error_threshold() == mod.DEFAULT_ERROR_THRESHOLD
