import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional


STRUCTURAL_CHARS = set('{}[]:,"')


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Enrich labeled confidence dataset with token categories and confidence features."
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        default=script_dir / "labeled_data.json",
        help="Input labeled data JSON file.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=script_dir / "labeled_data_v2_enriched.json",
        help="Output enriched JSON file.",
    )
    return parser.parse_args()


def is_structure_token(token: str) -> bool:
    return any(ch in STRUCTURAL_CHARS for ch in token)


def _structural_events(token: str) -> List[str]:
    return [ch for ch in token if ch in STRUCTURAL_CHARS]


def categorize_tokens(token_texts: List[str]) -> List[str]:
    categories: List[str] = []
    stack: List[Dict[str, Any]] = []

    for token in token_texts:
        if is_structure_token(token):
            categories.append("structure")
            for event in _structural_events(token):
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

        if stack and stack[-1].get("type") == "object" and stack[-1].get("expecting_key"):
            categories.append("key")
        else:
            categories.append("value")

    return categories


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


def _exp_or_none(logprob: Optional[float]) -> Optional[float]:
    if logprob is None:
        return None
    return math.exp(logprob)


def _strict_valid_json(result: Any) -> bool:
    if not isinstance(result, str):
        return False
    try:
        json.loads(result)
        return True
    except json.JSONDecodeError:
        return False


def _extract_token_text(token_row: Any) -> str:
    if isinstance(token_row, list) and token_row and isinstance(token_row[0], str):
        return token_row[0]
    return ""


def _extract_logprob_pair(token_row: Any) -> tuple[Optional[float], Optional[float]]:
    if not isinstance(token_row, list) or len(token_row) < 4:
        return None, None
    lp1 = _safe_float(token_row[1])
    lp2 = _safe_float(token_row[3])
    return lp1, lp2


def compute_confidence_features(tokens: List[Any], categories: List[str]) -> Dict[str, Any]:
    top1_logprobs: List[float] = []
    top2_logprobs: List[float] = []
    key_logprobs: List[float] = []
    value_logprobs: List[float] = []
    structure_logprobs: List[float] = []

    min_p: Optional[float] = None
    min_prob_delta: Optional[float] = None
    max_top2: Optional[float] = None

    for idx, token_row in enumerate(tokens):
        lp1, lp2 = _extract_logprob_pair(token_row)
        if lp1 is None:
            continue

        top1_logprobs.append(lp1)

        category = categories[idx] if idx < len(categories) else "value"
        if category == "key":
            key_logprobs.append(lp1)
        elif category == "structure":
            structure_logprobs.append(lp1)
        else:
            value_logprobs.append(lp1)

        p1 = math.exp(lp1)
        if min_p is None or p1 < min_p:
            min_p = p1

        if lp2 is not None:
            top2_logprobs.append(lp2)
            p2 = math.exp(lp2)
            delta = p1 - p2
            if min_prob_delta is None or delta < min_prob_delta:
                min_prob_delta = delta
            if max_top2 is None or p2 > max_top2:
                max_top2 = p2

    avg_logprob_seq = _mean(top1_logprobs)
    avg_logprob_key = _mean(key_logprobs)
    avg_logprob_value = _mean(value_logprobs)
    avg_logprob_structure = _mean(structure_logprobs)

    value_structure_logprob_gap: Optional[float]
    if avg_logprob_value is None or avg_logprob_structure is None:
        value_structure_logprob_gap = None
    else:
        value_structure_logprob_gap = avg_logprob_value - avg_logprob_structure

    return {
        "token_count": len(tokens),
        "is_truncated_1024": len(tokens) >= 1024,
        "min_p": min_p,
        "min_prob_delta": min_prob_delta,
        "max_top2": max_top2,
        "avg_logprob_seq": avg_logprob_seq,
        "avg_logprob_key": avg_logprob_key,
        "avg_logprob_value": avg_logprob_value,
        "avg_logprob_structure": avg_logprob_structure,
        "avg_p_seq": _exp_or_none(avg_logprob_seq),
        "avg_p_key": _exp_or_none(avg_logprob_key),
        "avg_p_value": _exp_or_none(avg_logprob_value),
        "avg_p_structure": _exp_or_none(avg_logprob_structure),
        "value_structure_logprob_gap": value_structure_logprob_gap,
        "count_key_tokens": len(key_logprobs),
        "count_value_tokens": len(value_logprobs),
        "count_structure_tokens": len(structure_logprobs),
    }


def enrich_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    enriched = dict(entry)
    tokens = entry.get("tokens")
    token_rows: List[Any] = tokens if isinstance(tokens, list) else []
    token_texts = [_extract_token_text(row) for row in token_rows]

    categories = categorize_tokens(token_texts)
    valid_json = _strict_valid_json(entry.get("result"))
    metrics = compute_confidence_features(token_rows, categories)

    enriched["valid_json"] = valid_json
    enriched["token_categories"] = categories
    enriched.update(metrics)
    return enriched


def enrich_dataset(data: List[Any]) -> List[Dict[str, Any]]:
    enriched_data: List[Dict[str, Any]] = []
    for item in data:
        if isinstance(item, dict):
            enriched_data.append(enrich_entry(item))
    return enriched_data


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    input_path = args.input_file.resolve()
    output_path = args.output_file.resolve()

    data = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Input JSON must be a list of entries.")

    enriched = enrich_dataset(data)
    _write_json(output_path, enriched)

    valid_count = sum(1 for entry in enriched if entry.get("valid_json") is True)
    truncated_count = sum(1 for entry in enriched if entry.get("is_truncated_1024") is True)

    print(f"Input entries:   {len(data)}")
    print(f"Output entries:  {len(enriched)}")
    print(f"valid_json=true: {valid_count}")
    print(f"valid_json=false:{len(enriched) - valid_count}")
    print(f"truncated_1024:  {truncated_count}")
    print(f"Output:          {output_path}")


if __name__ == "__main__":
    main()
