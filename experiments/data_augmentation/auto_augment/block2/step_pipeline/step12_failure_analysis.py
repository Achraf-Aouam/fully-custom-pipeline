from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence


FAILURE_MISSING_GT = "missing_gt_in_final_template"
FAILURE_GT_RENAME_ATTEMPT = "gt_rename_attempt"
FAILURE_LOW_CONFIDENCE_EXTRA = "low_confidence_extra"
FAILURE_VEHICLE_BASELINE_GAP = "vehicle_baseline_gap"
FAILURE_INVALID_LLM_RESPONSE = "invalid_llm_response"


def _to_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _low_confidence_extras(
    result: Mapping[str, Any],
    *,
    threshold: float,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for section_key in ("step03_extra_records", "step04_extra_records"):
        section = result.get(section_key, [])
        if not isinstance(section, list):
            continue
        for item in section:
            if not isinstance(item, dict):
                continue
            confidence = _to_float(item.get("confidence", 0.0))
            if confidence >= threshold:
                continue
            rows.append(
                {
                    "failure_type": FAILURE_LOW_CONFIDENCE_EXTRA,
                    "severity": "low",
                    "expected": "high-confidence extra placeholder",
                    "actual": str(item.get("key", "")),
                    "confidence": round(confidence, 3),
                    "context": str(item.get("matched_text", ""))[:160],
                }
            )
    return rows


def _invalid_response_rows(result: Mapping[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    diagnostics = result.get("diagnostics", {})
    if not isinstance(diagnostics, dict):
        return rows

    for section_name in ("missing_gt", "extra_inference", "review"):
        section = diagnostics.get(section_name, {})
        if not isinstance(section, dict):
            continue
        for item in section.get("chunk_reports", []):
            if not isinstance(item, dict):
                continue
            status = str(item.get("status", ""))
            if status == "ok":
                continue
            rows.append(
                {
                    "failure_type": FAILURE_INVALID_LLM_RESPONSE,
                    "severity": "medium",
                    "expected": "valid structured LLM response",
                    "actual": f"{section_name}:{status}",
                    "confidence": 0.0,
                    "context": str(item.get("error", ""))[:160],
                }
            )
    return rows


def extract_failure_slices(
    results: Sequence[Mapping[str, Any]],
    *,
    low_confidence_threshold: float = 0.6,
    vehicle_coverage_threshold: float = 45.0,
) -> List[Dict[str, Any]]:
    slices: List[Dict[str, Any]] = []

    for result in results:
        doc_id = str(result.get("doc_id", "unknown"))
        corpus = str(result.get("corpus_name", "unknown"))
        evaluation = result.get("evaluation", {})
        gt_missing = (
            evaluation.get("gt_missing_keys", [])
            if isinstance(evaluation, dict)
            else []
        )
        if isinstance(gt_missing, list):
            for key in gt_missing:
                slices.append(
                    {
                        "doc_id": doc_id,
                        "corpus": corpus,
                        "failure_type": FAILURE_MISSING_GT,
                        "severity": "high",
                        "expected": str(key),
                        "actual": "missing_from_template_v4",
                        "confidence": 0.0,
                        "context": str(
                            result.get("block1_input", {}).get("initial_missing_gt_keys", [])
                        )[:160],
                    }
                )

        review = result.get("step04_review", {})
        if isinstance(review, dict):
            for item in review.get("ignored_gt_mutations", []):
                if not isinstance(item, dict):
                    continue
                slices.append(
                    {
                        "doc_id": doc_id,
                        "corpus": corpus,
                        "failure_type": FAILURE_GT_RENAME_ATTEMPT,
                        "severity": "medium",
                        "expected": str(item.get("placeholder", "")),
                        "actual": str(item.get("attempted_value", "")),
                        "confidence": 0.0,
                        "context": str(item.get("reason", ""))[:160],
                    }
                )

        for row in _low_confidence_extras(result, threshold=low_confidence_threshold):
            row["doc_id"] = doc_id
            row["corpus"] = corpus
            slices.append(row)

        for row in _invalid_response_rows(result):
            row["doc_id"] = doc_id
            row["corpus"] = corpus
            slices.append(row)

        if corpus == "vehicle":
            coverage = _to_float(
                dict(evaluation).get("extra_baseline_coverage_pct")
                if isinstance(evaluation, dict)
                else 0.0
            )
            if coverage < vehicle_coverage_threshold:
                slices.append(
                    {
                        "doc_id": doc_id,
                        "corpus": corpus,
                        "failure_type": FAILURE_VEHICLE_BASELINE_GAP,
                        "severity": "medium",
                        "expected": f">={vehicle_coverage_threshold}",
                        "actual": round(coverage, 2),
                        "confidence": 0.0,
                        "context": "VEHICLE manual baseline coverage below threshold",
                    }
                )

    for index, item in enumerate(slices, start=1):
        item["slice_id"] = f"slice_{index:06d}"

    return slices


def summarize_failure_slices(slices: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    by_corpus: Dict[str, Dict[str, int]] = {}
    for item in slices:
        corpus = str(item.get("corpus", "unknown"))
        failure_type = str(item.get("failure_type", "unknown"))
        bucket = by_corpus.setdefault(corpus, {})
        bucket[failure_type] = bucket.get(failure_type, 0) + 1

    totals: Dict[str, int] = {}
    for corpus_bucket in by_corpus.values():
        for failure_type, count in corpus_bucket.items():
            totals[failure_type] = totals.get(failure_type, 0) + count

    return {
        "total_slices": len(slices),
        "by_corpus": by_corpus,
        "totals_by_type": totals,
    }


def build_failure_html(
    slices: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
    *,
    run_id: str,
    sample_limit: int = 500,
) -> str:
    summary_rows: List[str] = []
    for corpus, counts in sorted(summary.get("by_corpus", {}).items()):
        for failure_type, count in sorted(counts.items()):
            summary_rows.append(
                "<tr>"
                f"<td>{html.escape(corpus)}</td>"
                f"<td>{html.escape(failure_type)}</td>"
                f"<td>{html.escape(str(count))}</td>"
                "</tr>"
            )

    sample_rows: List[str] = []
    for item in list(slices)[:sample_limit]:
        sample_rows.append(
            "<tr>"
            f"<td>{html.escape(str(item.get('slice_id', '')))}</td>"
            f"<td>{html.escape(str(item.get('corpus', '')))}</td>"
            f"<td>{html.escape(str(item.get('doc_id', '')))}</td>"
            f"<td>{html.escape(str(item.get('failure_type', '')))}</td>"
            f"<td>{html.escape(str(item.get('severity', '')))}</td>"
            f"<td>{html.escape(str(item.get('expected', '')))}</td>"
            f"<td>{html.escape(str(item.get('actual', '')))}</td>"
            f"<td>{html.escape(str(item.get('context', '')))}</td>"
            "</tr>"
        )

    return (
        "<html><head><meta charset='utf-8'><title>Block2 Failure Slices</title>"
        "<style>body{font-family:Segoe UI,Arial,sans-serif;margin:24px;}"
        "table{border-collapse:collapse;width:100%;}th,td{border:1px solid #ccc;padding:6px 8px;font-size:13px;vertical-align:top;}"
        "th{background:#f2f2f2;text-align:left;}h1,h2{margin:0 0 12px 0;}"
        "</style></head><body>"
        f"<h1>Block2 Failure Slice Report</h1><p>Run: {html.escape(run_id)}</p>"
        f"<p>Total slices: {html.escape(str(summary.get('total_slices', 0)))}</p>"
        "<h2>Summary by corpus and type</h2>"
        "<table><thead><tr><th>Corpus</th><th>Failure type</th><th>Count</th></tr></thead><tbody>"
        + "".join(summary_rows)
        + "</tbody></table>"
        "<h2>Sample slices</h2>"
        "<table><thead><tr>"
        "<th>ID</th><th>Corpus</th><th>Doc</th><th>Type</th><th>Severity</th><th>Expected</th><th>Actual</th><th>Context</th>"
        "</tr></thead><tbody>" + "".join(sample_rows) + "</tbody></table>"
        "</body></html>"
    )


def write_failure_artifacts(
    slices: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
    *,
    run_dir: Path,
    run_id: str,
) -> Dict[str, str]:
    json_path = run_dir / "failure_slices.json"
    summary_path = run_dir / "failure_summary.json"
    html_path = run_dir / "failure_report.html"

    json_path.write_text(
        json.dumps(list(slices), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary_path.write_text(
        json.dumps(dict(summary), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    html_path.write_text(
        build_failure_html(slices, summary, run_id=run_id), encoding="utf-8"
    )

    return {
        "json": str(json_path),
        "summary": str(summary_path),
        "html": str(html_path),
    }
