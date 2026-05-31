import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score


FEATURE_COLUMNS = [
    "min_p",
    "min_prob_delta",
    "avg_p_seq",
    "avg_logprob_seq",
    "avg_logprob_value",
    "avg_p_structure",
    "max_top2",
    "avg_p_value",
    "valid_json",
]

BEST_PARAMS = {
    "learning_rate": 0.01,
    "max_depth": 3,
    "n_estimators": 200,
    "scale_pos_weight": 2,
    "subsample": 0.7,
}


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Train and export confidence error XGBoost artifact."
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        default=script_dir / "data" / "labeled_data_enriched.json",
        help="Path to enriched labeled data JSON.",
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=script_dir / "artifacts",
        help="Output artifact directory.",
    )
    parser.add_argument(
        "--model-file",
        type=str,
        default="confidence_error_xgb_model.ubj",
        help="Model filename to write.",
    )
    parser.add_argument(
        "--metadata-file",
        type=str,
        default="confidence_error_xgb_metadata.json",
        help="Metadata filename to write.",
    )
    return parser.parse_args()


def _safe_float(value: Any) -> float:
    if isinstance(value, bool):
        return float(int(value))
    if isinstance(value, (int, float)):
        return float(value)
    raise ValueError(f"Expected numeric value, got {type(value).__name__}.")


def _load_dataset(input_path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Input JSON must be a list of records.")

    x_rows: List[List[float]] = []
    y_rows: List[int] = []
    for idx, row in enumerate(raw):
        if not isinstance(row, dict):
            continue

        try:
            features = [_safe_float(row[col]) for col in FEATURE_COLUMNS]
            # Match notebook behavior: valid_json as int.
            features[-1] = float(int(features[-1]))
        except Exception as exc:
            raise ValueError(f"Invalid feature row at index {idx}: {exc}") from exc

        is_correct = row.get("is_correct")
        if not isinstance(is_correct, bool):
            raise ValueError(
                f"Row {idx} has invalid is_correct value: {type(is_correct).__name__}"
            )

        x_rows.append(features)
        y_rows.append(1 if is_correct is False else 0)

    if not x_rows:
        raise ValueError("No valid training rows found in input dataset.")

    return np.array(x_rows, dtype=float), np.array(y_rows, dtype=int)


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    input_path = args.input_file.resolve()
    artifact_dir = args.artifact_dir.resolve()
    model_path = artifact_dir / args.model_file
    metadata_path = artifact_dir / args.metadata_file

    x_data, y_data = _load_dataset(input_path)

    model = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        use_label_encoder=False,
        **BEST_PARAMS,
    )
    model.fit(x_data, y_data)

    artifact_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_path))

    # Validate that the exported artifact is loadable and inferable.
    validator = xgb.XGBClassifier()
    validator.load_model(str(model_path))
    probs = validator.predict_proba(x_data)
    if probs.ndim != 2 or probs.shape[1] < 2:
        raise RuntimeError(
            f"Invalid predict_proba output shape after reload: {probs.shape}"
        )

    error_probs = probs[:, 1]
    metadata = {
        "feature_columns": FEATURE_COLUMNS,
        "best_params": BEST_PARAMS,
        "model_file": args.model_file,
        "average_precision": float(average_precision_score(y_data, error_probs)),
        "n_samples": int(len(y_data)),
        "n_incorrect": int((y_data == 1).sum()),
        "n_correct": int((y_data == 0).sum()),
    }
    _write_json(metadata_path, metadata)

    print(f"Input: {input_path}")
    print(f"Model: {model_path}")
    print(f"Metadata: {metadata_path}")
    print(f"Rows: {len(y_data)} | Incorrect: {metadata['n_incorrect']}")
    print("Validation: model reload + predict_proba succeeded")


if __name__ == "__main__":
    main()
