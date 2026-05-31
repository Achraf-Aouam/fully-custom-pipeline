from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set

from auto_augment.block2.step_pipeline.step06_metrics import normalize_extra_root


PLACEHOLDER_PATTERN = re.compile(r"\{\{([A-Za-z0-9_]+)\}\}")


def _extract_placeholder_names(text: str) -> Set[str]:
    return {match.group(1) for match in PLACEHOLDER_PATTERN.finditer(text)}


def _extract_roots(names: Iterable[str]) -> Set[str]:
    return {normalize_extra_root(name) for name in names}


def _safe_read(path_str: str) -> str:
    if not path_str:
        return ""
    path = Path(path_str)
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _jaccard(a: Set[str], b: Set[str]) -> Optional[float]:
    if not a and not b:
        return 100.0
    union = a | b
    if not union:
        return None
    return round(len(a & b) / len(union) * 100.0, 2)


def _load_block1_result_map(
    block1_results_path: Optional[str],
) -> Dict[str, Mapping[str, Any]]:
    if not block1_results_path:
        return {}
    path = Path(block1_results_path)
    if not path.exists():
        return {}

    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("results", payload)
    if not isinstance(rows, list):
        return {}

    out: Dict[str, Mapping[str, Any]] = {}
    for item in rows:
        if not isinstance(item, dict):
            continue
        doc_id = str(item.get("doc_id", "")).strip()
        if doc_id:
            out[doc_id] = item
    return out


def build_template_comparison(
    block2_results: Sequence[Mapping[str, Any]],
    *,
    block1_results_path: Optional[str] = None,
    manual_vehicle_extra_baseline: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    block1_map = _load_block1_result_map(block1_results_path)

    rows: List[Dict[str, Any]] = []
    by_corpus: Dict[str, List[Dict[str, Any]]] = {}
    vehicle_block1_roots: Set[str] = set()
    vehicle_block2_roots: Set[str] = set()

    for result in block2_results:
        doc_id = str(result.get("doc_id", "unknown"))
        corpus = str(result.get("corpus_name", "unknown"))

        manual_text = _safe_read(str(result.get("template_path", "")))
        manual_names = _extract_placeholder_names(manual_text)
        manual_roots = _extract_roots(manual_names)

        block2_text = str(result.get("template_v4", ""))
        block2_names = _extract_placeholder_names(block2_text)
        block2_roots = _extract_roots(block2_names)

        block1_item = block1_map.get(doc_id)
        block1_text = ""
        if block1_item is not None:
            block1_text = str(block1_item.get("reconstructed_text", ""))
        block1_names = _extract_placeholder_names(block1_text)
        block1_roots = _extract_roots(block1_names)

        if corpus == "vehicle":
            vehicle_block1_roots.update(block1_roots)
            vehicle_block2_roots.update(block2_roots)

        row = {
            "doc_id": doc_id,
            "corpus": corpus,
            "manual_placeholder_count": len(manual_names),
            "block1_placeholder_count": (
                len(block1_names) if block1_item is not None else None
            ),
            "block2_placeholder_count": len(block2_names),
            "manual_vs_block1_jaccard_pct": (
                _jaccard(manual_roots, block1_roots)
                if block1_item is not None
                else None
            ),
            "manual_vs_block2_jaccard_pct": _jaccard(manual_roots, block2_roots),
            "block1_vs_block2_jaccard_pct": (
                _jaccard(block1_roots, block2_roots)
                if block1_item is not None
                else None
            ),
            "block2_extra_over_manual": len(block2_roots - manual_roots),
            "block1_extra_over_manual": (
                len(block1_roots - manual_roots) if block1_item is not None else None
            ),
            "gt_recall_pct": _safe_float(
                result.get("evaluation", {}).get("gt_recall_pct", 0.0)
            ),
            "extra_placeholder_count": _safe_float(
                result.get("evaluation", {}).get("extra_placeholder_count", 0.0)
            ),
        }
        rows.append(row)
        by_corpus.setdefault(corpus, []).append(row)

    corpus_summary: Dict[str, Any] = {}
    for corpus, items in sorted(by_corpus.items()):
        if not items:
            continue
        b2_j = [
            _safe_float(row.get("manual_vs_block2_jaccard_pct"))
            for row in items
            if row.get("manual_vs_block2_jaccard_pct") is not None
        ]
        b1_j = [
            _safe_float(row.get("manual_vs_block1_jaccard_pct"))
            for row in items
            if row.get("manual_vs_block1_jaccard_pct") is not None
        ]
        gt_recall = [_safe_float(row.get("gt_recall_pct")) for row in items]
        extra_count = [_safe_float(row.get("extra_placeholder_count")) for row in items]

        corpus_summary[corpus] = {
            "docs": len(items),
            "avg_manual_vs_block2_jaccard_pct": (
                round(sum(b2_j) / len(b2_j), 2) if b2_j else None
            ),
            "avg_manual_vs_block1_jaccard_pct": (
                round(sum(b1_j) / len(b1_j), 2) if b1_j else None
            ),
            "avg_gt_recall_pct": (
                round(sum(gt_recall) / len(gt_recall), 2) if gt_recall else 0.0
            ),
            "avg_extra_placeholder_count": (
                round(sum(extra_count) / len(extra_count), 2) if extra_count else 0.0
            ),
        }

    vehicle_baseline = None
    if manual_vehicle_extra_baseline:
        b2_inter = len(vehicle_block2_roots & manual_vehicle_extra_baseline)
        b1_inter = len(vehicle_block1_roots & manual_vehicle_extra_baseline)
        union_b2 = vehicle_block2_roots | manual_vehicle_extra_baseline
        union_b1 = vehicle_block1_roots | manual_vehicle_extra_baseline
        vehicle_baseline = {
            "manual_vehicle_baseline_size": len(manual_vehicle_extra_baseline),
            "block2_coverage_pct": (
                round(b2_inter / len(manual_vehicle_extra_baseline) * 100.0, 2)
                if manual_vehicle_extra_baseline
                else None
            ),
            "block1_coverage_pct": (
                round(b1_inter / len(manual_vehicle_extra_baseline) * 100.0, 2)
                if manual_vehicle_extra_baseline and vehicle_block1_roots
                else None
            ),
            "block2_jaccard_pct": (
                round(b2_inter / len(union_b2) * 100.0, 2) if union_b2 else None
            ),
            "block1_jaccard_pct": (
                round(b1_inter / len(union_b1) * 100.0, 2) if union_b1 else None
            ),
        }

    return {
        "rows": rows,
        "corpus_summary": corpus_summary,
        "block1_results_path": block1_results_path,
        "vehicle_manual_baseline": vehicle_baseline,
        "docs_with_block1": sum(
            1 for row in rows if row.get("block1_placeholder_count") is not None
        ),
    }


def build_template_comparison_html(
    report: Mapping[str, Any],
    *,
    run_id: str,
    max_rows: int = 400,
) -> str:
    summary_rows: List[str] = []
    for corpus, item in sorted(report.get("corpus_summary", {}).items()):
        summary_rows.append(
            "<tr>"
            f"<td>{html.escape(corpus)}</td>"
            f"<td>{html.escape(str(item.get('docs', 0)))}</td>"
            f"<td>{html.escape(str(item.get('avg_gt_recall_pct')))}</td>"
            f"<td>{html.escape(str(item.get('avg_extra_placeholder_count')))}</td>"
            f"<td>{html.escape(str(item.get('avg_manual_vs_block1_jaccard_pct')))}</td>"
            f"<td>{html.escape(str(item.get('avg_manual_vs_block2_jaccard_pct')))}</td>"
            "</tr>"
        )

    detail_rows: List[str] = []
    for item in list(report.get("rows", []))[:max_rows]:
        detail_rows.append(
            "<tr>"
            f"<td>{html.escape(str(item.get('doc_id', '')))}</td>"
            f"<td>{html.escape(str(item.get('corpus', '')))}</td>"
            f"<td>{html.escape(str(item.get('manual_placeholder_count')))}</td>"
            f"<td>{html.escape(str(item.get('block1_placeholder_count')))}</td>"
            f"<td>{html.escape(str(item.get('block2_placeholder_count')))}</td>"
            f"<td>{html.escape(str(item.get('manual_vs_block1_jaccard_pct')))}</td>"
            f"<td>{html.escape(str(item.get('manual_vs_block2_jaccard_pct')))}</td>"
            f"<td>{html.escape(str(item.get('block1_vs_block2_jaccard_pct')))}</td>"
            "</tr>"
        )

    vehicle_block = report.get("vehicle_manual_baseline")
    vehicle_html = ""
    if isinstance(vehicle_block, dict):
        vehicle_html = (
            "<h2>VEHICLE manual baseline extras</h2>"
            "<table><thead><tr><th>Baseline size</th><th>Block1 coverage %</th><th>Block2 coverage %</th><th>Block1 jaccard %</th><th>Block2 jaccard %</th></tr></thead><tbody>"
            "<tr>"
            f"<td>{html.escape(str(vehicle_block.get('manual_vehicle_baseline_size')))}</td>"
            f"<td>{html.escape(str(vehicle_block.get('block1_coverage_pct')))}</td>"
            f"<td>{html.escape(str(vehicle_block.get('block2_coverage_pct')))}</td>"
            f"<td>{html.escape(str(vehicle_block.get('block1_jaccard_pct')))}</td>"
            f"<td>{html.escape(str(vehicle_block.get('block2_jaccard_pct')))}</td>"
            "</tr></tbody></table>"
        )

    return (
        "<html><head><meta charset='utf-8'><title>Block2 Template Comparison</title>"
        "<style>body{font-family:Segoe UI,Arial,sans-serif;margin:24px;}"
        "table{border-collapse:collapse;width:100%;margin-bottom:18px;}th,td{border:1px solid #ccc;padding:6px 8px;font-size:13px;}"
        "th{background:#f2f2f2;text-align:left;}h1,h2{margin:0 0 12px 0;}"
        "</style></head><body>"
        f"<h1>Template Comparison Report</h1><p>Run: {html.escape(run_id)}</p>"
        f"<p>Block1 source: {html.escape(str(report.get('block1_results_path') or '-'))}</p>"
        "<h2>Corpus summary</h2>"
        "<table><thead><tr>"
        "<th>Corpus</th><th>Docs</th><th>Avg GT recall %</th><th>Avg extra placeholders</th>"
        "<th>Avg manual vs block1 jaccard %</th><th>Avg manual vs block2 jaccard %</th>"
        "</tr></thead><tbody>"
        + "".join(summary_rows)
        + "</tbody></table>"
        + vehicle_html
        + "<h2>Per-document details</h2>"
        + "<table><thead><tr>"
        + "<th>Doc ID</th><th>Corpus</th><th>Manual count</th><th>Block1 count</th><th>Block2 count</th>"
        + "<th>Manual-Block1 jaccard</th><th>Manual-Block2 jaccard</th><th>Block1-Block2 jaccard</th>"
        + "</tr></thead><tbody>"
        + "".join(detail_rows)
        + "</tbody></table></body></html>"
    )


def write_template_comparison_artifacts(
    report: Mapping[str, Any],
    *,
    run_dir: Path,
    run_id: str,
) -> Dict[str, str]:
    json_path = run_dir / "template_comparison.json"
    html_path = run_dir / "template_comparison.html"

    json_path.write_text(
        json.dumps(dict(report), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    html_path.write_text(
        build_template_comparison_html(report, run_id=run_id), encoding="utf-8"
    )

    return {
        "json": str(json_path),
        "html": str(html_path),
    }
