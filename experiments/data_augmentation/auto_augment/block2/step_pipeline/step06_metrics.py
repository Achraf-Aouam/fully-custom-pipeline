from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set


DEFAULT_EVAL_EXCLUDED_KEYS_BY_CORPUS: Dict[str, Set[str]] = {"vehicle": {"category"}}
PLACEHOLDER_PATTERN = re.compile(r"\{\{([A-Za-z0-9_]+)\}\}")


def normalize_eval_exclusions(
    exclude_keys_by_corpus: Optional[Dict[str, Set[str]]] = None,
) -> Dict[str, Set[str]]:
    source = (
        DEFAULT_EVAL_EXCLUDED_KEYS_BY_CORPUS
        if exclude_keys_by_corpus is None
        else exclude_keys_by_corpus
    )
    return {
        corpus.casefold(): {item.strip() for item in keys}
        for corpus, keys in source.items()
    }


def excluded_keys_for_corpus(
    corpus_name: str,
    exclusions: Dict[str, Set[str]],
) -> Set[str]:
    excluded = set(exclusions.get(corpus_name.casefold(), set()))
    excluded.update(exclusions.get("*", set()))
    return excluded


def normalize_extra_root(name: str) -> str:
    lower = name.strip().casefold()
    return re.sub(r"_\d+$", "", lower)


def extract_placeholder_names(text: str) -> Set[str]:
    return {match.group(1) for match in PLACEHOLDER_PATTERN.finditer(text)}


def extract_placeholder_roots(text: str) -> Set[str]:
    return {normalize_extra_root(name) for name in extract_placeholder_names(text)}


def load_manual_vehicle_baseline(project_root: Path) -> Set[str]:
    baseline_dir = project_root / "datasets" / "source" / "vehicle" / "VEHICLE_template"
    roots: Set[str] = set()
    if not baseline_dir.exists():
        return roots

    for path in baseline_dir.rglob("*.md"):
        text = path.read_text(encoding="utf-8")
        roots.update(extract_placeholder_roots(text))

    return roots


def _manual_template_roots(template_path: str) -> Set[str]:
    if not template_path:
        return set()
    path = Path(template_path)
    if not path.exists():
        return set()
    return extract_placeholder_roots(path.read_text(encoding="utf-8"))


def _jaccard(a: Set[str], b: Set[str]) -> Optional[float]:
    if not a and not b:
        return 100.0
    union = a | b
    if not union:
        return None
    return round(len(a & b) / len(union) * 100.0, 2)


def evaluate_document_result(
    result: Dict[str, Any],
    *,
    exclusions: Dict[str, Set[str]],
    manual_vehicle_extra_baseline: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    corpus = str(result.get("corpus_name", "unknown"))
    gt = dict(result.get("gt", {}))
    excluded = excluded_keys_for_corpus(corpus, exclusions)

    gt_keys = [key for key in gt.keys() if key not in excluded]
    nullable_excluded_keys = [key for key in gt_keys if gt.get(key) is None]
    gt_non_null_keys = [key for key in gt_keys if gt.get(key) is not None]
    final_placeholders = extract_placeholder_names(str(result.get("template_v4", "")))
    block1_placeholders = extract_placeholder_names(str(result.get("template_v1", "")))
    gt_matched = [key for key in gt_non_null_keys if key in final_placeholders]
    gt_missing = [key for key in gt_non_null_keys if key not in final_placeholders]
    initial_missing = [key for key in gt_non_null_keys if key not in block1_placeholders]
    recovered_missing = [key for key in initial_missing if key in final_placeholders]

    gt_total = len(gt_non_null_keys)
    gt_recall = round(len(gt_matched) / gt_total * 100.0, 1) if gt_total else 0.0

    non_gt_names = sorted(final_placeholders - set(gt.keys()))
    extra_roots = {normalize_extra_root(name) for name in non_gt_names}

    baseline_coverage = None
    baseline_jaccard = None
    if corpus == "vehicle" and manual_vehicle_extra_baseline:
        intersection = extra_roots & manual_vehicle_extra_baseline
        baseline_coverage = round(
            len(intersection) / len(manual_vehicle_extra_baseline) * 100.0,
            1,
        )
        baseline_jaccard = _jaccard(extra_roots, manual_vehicle_extra_baseline)

    manual_template_roots = _manual_template_roots(str(result.get("template_path", "")))
    manual_template_jaccard = _jaccard(extract_placeholder_roots(str(result.get("template_v4", ""))), manual_template_roots)

    review = dict(result.get("step04_review", {}))
    cloud_rename_count = len(dict(result.get("renames_applied", {})))
    cloud_extra_count = len(list(result.get("step04_extra_records", [])))
    ignored_gt_mutation_count = len(list(review.get("ignored_gt_mutations", [])))

    recovered_rate = (
        round(len(recovered_missing) / len(initial_missing) * 100.0, 1)
        if initial_missing
        else 100.0
    )

    return {
        "doc_id": result.get("doc_id"),
        "corpus": corpus,
        "gt_total": gt_total,
        "gt_matched": len(gt_matched),
        "gt_recall_pct": gt_recall,
        "gt_total_including_nullables": len(gt_keys),
        "gt_non_null_total": gt_total,
        "gt_non_null_matched": len(gt_matched),
        "gt_nullable_excluded_count": len(nullable_excluded_keys),
        "gt_nullable_excluded_keys": nullable_excluded_keys,
        "gt_missing_keys": gt_missing,
        "initial_missing_gt_keys": initial_missing,
        "missing_gt_recovered_count": len(recovered_missing),
        "missing_gt_recovered_rate_pct": recovered_rate,
        "extra_placeholder_count": len(non_gt_names),
        "extra_placeholder_roots": sorted(extra_roots),
        "extra_baseline_coverage_pct": baseline_coverage,
        "extra_baseline_jaccard_pct": baseline_jaccard,
        "manual_template_jaccard_pct": manual_template_jaccard,
        "cloud_review_rename_count": cloud_rename_count,
        "cloud_review_extra_count": cloud_extra_count,
        "ignored_gt_mutation_count": ignored_gt_mutation_count,
    }


def summarize_corpus_metrics(
    evaluations: Sequence[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    by_corpus: Dict[str, List[Dict[str, Any]]] = {}
    for item in evaluations:
        by_corpus.setdefault(str(item.get("corpus", "unknown")), []).append(item)

    summary: Dict[str, Dict[str, Any]] = {}
    for corpus, rows in by_corpus.items():
        gt_total = sum(int(row.get("gt_total", 0)) for row in rows)
        gt_matched = sum(int(row.get("gt_matched", 0)) for row in rows)
        recall = round(gt_matched / gt_total * 100.0, 1) if gt_total else 0.0
        gt_total_including_nullables = sum(
            int(row.get("gt_total_including_nullables", row.get("gt_total", 0)))
            for row in rows
        )
        gt_nullable_excluded_total = sum(
            int(row.get("gt_nullable_excluded_count", 0)) for row in rows
        )

        def _avg(key: str) -> Optional[float]:
            values = [
                float(row[key])
                for row in rows
                if row.get(key) is not None
            ]
            if not values:
                return None
            return round(sum(values) / len(values), 2)

        summary[corpus] = {
            "docs": len(rows),
            "gt_total": gt_total,
            "gt_matched": gt_matched,
            "gt_recall_pct": recall,
            "gt_non_null_total": gt_total,
            "gt_non_null_matched": gt_matched,
            "gt_total_including_nullables": gt_total_including_nullables,
            "gt_nullable_excluded_total": gt_nullable_excluded_total,
            "avg_extra_placeholders": _avg("extra_placeholder_count") or 0.0,
            "avg_missing_gt_recovered_count": _avg("missing_gt_recovered_count") or 0.0,
            "avg_missing_gt_recovered_rate_pct": _avg(
                "missing_gt_recovered_rate_pct"
            )
            or 0.0,
            "avg_extra_baseline_coverage_pct": _avg("extra_baseline_coverage_pct"),
            "avg_extra_baseline_jaccard_pct": _avg("extra_baseline_jaccard_pct"),
            "avg_manual_template_jaccard_pct": _avg("manual_template_jaccard_pct"),
            "avg_cloud_review_rename_count": _avg("cloud_review_rename_count") or 0.0,
            "avg_cloud_review_extra_count": _avg("cloud_review_extra_count") or 0.0,
        }
    return summary
