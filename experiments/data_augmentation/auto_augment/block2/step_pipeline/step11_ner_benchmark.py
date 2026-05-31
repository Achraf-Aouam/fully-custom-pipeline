from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _avg(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return round(sum(values) / len(values), 2)


def _extract_meta_numbers(chunk_reports: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
    elapsed: List[float] = []
    prompt_chars: List[float] = []
    response_chars: List[float] = []

    for item in chunk_reports:
        meta = item.get("meta", {})
        if not isinstance(meta, dict):
            continue
        elapsed.append(_safe_float(meta.get("elapsed_s")))
        prompt_chars.append(_safe_float(meta.get("prompt_chars")))
        response_chars.append(_safe_float(meta.get("response_chars")))

    return {
        "avg_elapsed_s": _avg(elapsed),
        "avg_prompt_chars": _avg(prompt_chars),
        "avg_response_chars": _avg(response_chars),
    }


def compute_provider_benchmark(
    results: Sequence[Mapping[str, Any]],
    *,
    manual_vehicle_extra_baseline: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    by_corpus: Dict[str, List[Mapping[str, Any]]] = {}
    for result in results:
        by_corpus.setdefault(str(result.get("corpus_name", "unknown")), []).append(result)

    corpora_report: Dict[str, Any] = {}
    for corpus, corpus_results in sorted(by_corpus.items()):
        evals = [dict(item.get("evaluation", {})) for item in corpus_results]
        local_missing_meta = [
            _extract_meta_numbers(
                dict(item.get("diagnostics", {}).get("missing_gt", {})).get(
                    "chunk_reports", []
                )
            )
            for item in corpus_results
        ]
        local_extra_meta = [
            _extract_meta_numbers(
                dict(item.get("diagnostics", {}).get("extra_inference", {})).get(
                    "chunk_reports", []
                )
            )
            for item in corpus_results
        ]
        cloud_meta = [
            _extract_meta_numbers(
                dict(item.get("diagnostics", {}).get("review", {})).get(
                    "chunk_reports", []
                )
            )
            for item in corpus_results
        ]

        corpora_report[corpus] = {
            "docs": len(corpus_results),
            "avg_gt_recall_pct": _avg(
                [_safe_float(item.get("gt_recall_pct")) for item in evals]
            ),
            "avg_missing_gt_recovered_count": _avg(
                [_safe_float(item.get("missing_gt_recovered_count")) for item in evals]
            ),
            "avg_missing_gt_recovered_rate_pct": _avg(
                [
                    _safe_float(item.get("missing_gt_recovered_rate_pct"))
                    for item in evals
                ]
            ),
            "avg_extra_placeholder_count": _avg(
                [_safe_float(item.get("extra_placeholder_count")) for item in evals]
            ),
            "avg_manual_template_jaccard_pct": _avg(
                [_safe_float(item.get("manual_template_jaccard_pct")) for item in evals]
            ),
            "avg_vehicle_baseline_coverage_pct": _avg(
                [_safe_float(item.get("extra_baseline_coverage_pct")) for item in evals]
            )
            if corpus == "vehicle" and manual_vehicle_extra_baseline
            else None,
            "avg_cloud_review_rename_count": _avg(
                [_safe_float(item.get("cloud_review_rename_count")) for item in evals]
            ),
            "avg_cloud_review_extra_count": _avg(
                [_safe_float(item.get("cloud_review_extra_count")) for item in evals]
            ),
            "local_missing_gt": {
                "avg_elapsed_s": _avg([item["avg_elapsed_s"] for item in local_missing_meta]),
                "avg_prompt_chars": _avg(
                    [item["avg_prompt_chars"] for item in local_missing_meta]
                ),
                "avg_response_chars": _avg(
                    [item["avg_response_chars"] for item in local_missing_meta]
                ),
            },
            "local_extra_inference": {
                "avg_elapsed_s": _avg([item["avg_elapsed_s"] for item in local_extra_meta]),
                "avg_prompt_chars": _avg(
                    [item["avg_prompt_chars"] for item in local_extra_meta]
                ),
                "avg_response_chars": _avg(
                    [item["avg_response_chars"] for item in local_extra_meta]
                ),
            },
            "cloud_review": {
                "avg_elapsed_s": _avg([item["avg_elapsed_s"] for item in cloud_meta]),
                "avg_prompt_chars": _avg(
                    [item["avg_prompt_chars"] for item in cloud_meta]
                ),
                "avg_response_chars": _avg(
                    [item["avg_response_chars"] for item in cloud_meta]
                ),
            },
        }

    return {"corpora": corpora_report}


def build_provider_benchmark_html(benchmark: Mapping[str, Any], *, run_id: str) -> str:
    rows: List[str] = []
    for corpus, payload in sorted(benchmark.get("corpora", {}).items()):
        rows.append(
            "<tr>"
            f"<td>{html.escape(corpus)}</td>"
            f"<td>{html.escape(str(payload.get('docs', 0)))}</td>"
            f"<td>{html.escape(str(payload.get('avg_gt_recall_pct')))}</td>"
            f"<td>{html.escape(str(payload.get('avg_missing_gt_recovered_rate_pct')))}</td>"
            f"<td>{html.escape(str(payload.get('avg_extra_placeholder_count')))}</td>"
            f"<td>{html.escape(str(payload.get('avg_manual_template_jaccard_pct')))}</td>"
            f"<td>{html.escape(str(payload.get('avg_cloud_review_extra_count')))}</td>"
            f"<td>{html.escape(str(payload.get('avg_cloud_review_rename_count')))}</td>"
            "</tr>"
        )

    return (
        "<html><head><meta charset='utf-8'><title>Block2 Quality Report</title>"
        "<style>body{font-family:Segoe UI,Arial,sans-serif;margin:24px;}"
        "table{border-collapse:collapse;width:100%;}th,td{border:1px solid #ccc;padding:6px 8px;font-size:13px;}"
        "th{background:#f2f2f2;text-align:left;}h1,h2{margin:0 0 12px 0;}p{margin:6px 0 14px 0;}"
        "</style></head><body>"
        f"<h1>Block2 Quality Report</h1><p>Run: {html.escape(run_id)}</p>"
        "<table><thead><tr>"
        "<th>Corpus</th><th>Docs</th><th>Avg GT recall %</th>"
        "<th>Missing GT recovered %</th><th>Avg extra placeholders</th>"
        "<th>Manual template jaccard %</th><th>Cloud review extras</th><th>Cloud review renames</th>"
        "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
        "</body></html>"
    )


def write_provider_benchmark_artifacts(
    benchmark: Mapping[str, Any],
    *,
    run_dir: Path,
    run_id: str,
) -> Dict[str, str]:
    json_path = run_dir / "quality_report.json"
    html_path = run_dir / "quality_report.html"

    json_path.write_text(
        json.dumps(benchmark, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    html_path.write_text(
        build_provider_benchmark_html(benchmark, run_id=run_id),
        encoding="utf-8",
    )

    return {
        "json": str(json_path),
        "html": str(html_path),
    }
