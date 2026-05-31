import importlib.util
import json
import math
from pathlib import Path


def _load_module():
    module_path = Path("experiments/confidence_v2/data/enrich_labeled_data.py").resolve()
    spec = importlib.util.spec_from_file_location("enrich_labeled_data", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Failed to load enrich_labeled_data module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_categorize_tokens_with_object_and_array_context():
    mod = _load_module()
    tokens = ["{", "k1", ":", "v1", ",", "k2", ":", "[", "a", ",", "b", "]", "}"]
    categories = mod.categorize_tokens(tokens)
    assert categories == [
        "structure",
        "key",
        "structure",
        "value",
        "structure",
        "key",
        "structure",
        "structure",
        "value",
        "structure",
        "value",
        "structure",
        "structure",
    ]


def test_enrich_entry_metrics_and_alignment():
    mod = _load_module()
    entry = {
        "file": "sample.json",
        "result": "{\"a\": \"b\"}",
        "tokens": [
            ['{"', math.log(0.99), "x", math.log(0.005)],
            ["a", math.log(0.80), "z", math.log(0.10)],
            ['":', math.log(0.95), "x", math.log(0.03)],
            [' "', math.log(0.90), "x", math.log(0.05)],
            ["b", math.log(0.70), "c", math.log(0.20)],
            ['"}', math.log(0.96), "x", math.log(0.02)],
        ],
        "is_correct": True,
    }

    enriched = mod.enrich_entry(entry)

    assert enriched["valid_json"] is True
    assert len(enriched["token_categories"]) == len(entry["tokens"])
    assert enriched["token_categories"] == [
        "structure",
        "key",
        "structure",
        "structure",
        "value",
        "structure",
    ]
    assert enriched["token_count"] == 6
    assert enriched["is_truncated_1024"] is False
    assert enriched["count_key_tokens"] == 1
    assert enriched["count_value_tokens"] == 1
    assert enriched["count_structure_tokens"] == 4

    expected_min_p = min(0.99, 0.80, 0.95, 0.90, 0.70, 0.96)
    assert math.isclose(enriched["min_p"], expected_min_p, rel_tol=1e-9)

    deltas = [0.99 - 0.005, 0.80 - 0.10, 0.95 - 0.03, 0.90 - 0.05, 0.70 - 0.20, 0.96 - 0.02]
    assert math.isclose(enriched["min_prob_delta"], min(deltas), rel_tol=1e-9)
    assert math.isclose(enriched["max_top2"], max(0.005, 0.10, 0.03, 0.05, 0.20, 0.02), rel_tol=1e-9)

    avg_logprob_seq = sum(math.log(x) for x in [0.99, 0.80, 0.95, 0.90, 0.70, 0.96]) / 6
    assert math.isclose(enriched["avg_logprob_seq"], avg_logprob_seq, rel_tol=1e-9)
    assert math.isclose(enriched["avg_logprob_key"], math.log(0.80), rel_tol=1e-9)
    assert math.isclose(enriched["avg_logprob_value"], math.log(0.70), rel_tol=1e-9)
    avg_struct = sum(math.log(x) for x in [0.99, 0.95, 0.90, 0.96]) / 4
    assert math.isclose(enriched["avg_logprob_structure"], avg_struct, rel_tol=1e-9)
    assert math.isclose(
        enriched["value_structure_logprob_gap"],
        math.log(0.70) - avg_struct,
        rel_tol=1e-9,
    )

    assert math.isclose(enriched["avg_p_seq"], math.exp(avg_logprob_seq), rel_tol=1e-9)
    assert math.isclose(enriched["avg_p_key"], 0.80, rel_tol=1e-9)
    assert math.isclose(enriched["avg_p_value"], 0.70, rel_tol=1e-9)
    assert math.isclose(enriched["avg_p_structure"], math.exp(avg_struct), rel_tol=1e-9)


def test_empty_tokens_defaults():
    mod = _load_module()
    entry = {"file": "empty.json", "result": "{}", "tokens": [], "is_correct": False}
    enriched = mod.enrich_entry(entry)

    assert enriched["valid_json"] is True
    assert enriched["token_categories"] == []
    assert enriched["token_count"] == 0
    assert enriched["is_truncated_1024"] is False
    assert enriched["count_key_tokens"] == 0
    assert enriched["count_value_tokens"] == 0
    assert enriched["count_structure_tokens"] == 0
    assert enriched["min_p"] is None
    assert enriched["min_prob_delta"] is None
    assert enriched["max_top2"] is None
    assert enriched["avg_logprob_seq"] is None
    assert enriched["avg_logprob_key"] is None
    assert enriched["avg_logprob_value"] is None
    assert enriched["avg_logprob_structure"] is None
    assert enriched["avg_p_seq"] is None
    assert enriched["avg_p_key"] is None
    assert enriched["avg_p_value"] is None
    assert enriched["avg_p_structure"] is None
    assert enriched["value_structure_logprob_gap"] is None


def test_snapshot_regression_counts_and_integrity():
    mod = _load_module()
    source_path = Path("experiments/confidence_v2/data/labeled_data.json")
    raw = json.loads(source_path.read_text(encoding="utf-8"))
    enriched = mod.enrich_dataset(raw)

    assert len(enriched) == len(raw)

    valid_true = sum(1 for e in enriched if e["valid_json"] is True)
    valid_false = sum(1 for e in enriched if e["valid_json"] is False)
    trunc_true = sum(1 for e in enriched if e["is_truncated_1024"] is True)

    assert valid_true == 153
    assert valid_false == 3
    assert trunc_true == 1

    for src, dst in zip(raw, enriched):
        assert dst["tokens"] == src["tokens"]
        assert len(dst["token_categories"]) == len(src["tokens"])
