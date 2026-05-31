from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Set


def normalize_eval_exclusions(
    excluded: Optional[Dict[str, Set[str]]],
) -> Dict[str, Set[str]]:
    if not excluded:
        return {}
    return {corpus: set(keys) for corpus, keys in excluded.items()}


def filtered_decisions_for_result(
    result: Dict[str, Any],
    excluded_keys: Set[str],
) -> List[Dict[str, Any]]:
    return [
        d for d in result.get("decisions", []) if d["key"] not in excluded_keys
    ]


def compute_per_key_metrics(
    results: Sequence[Dict[str, Any]],
    *,
    excluded_keys_by_corpus: Optional[Dict[str, Set[str]]] = None,
) -> List[Dict[str, Any]]:
    exclusions = normalize_eval_exclusions(excluded_keys_by_corpus)
    key_stats: Dict[str, Dict[str, int]] = {}

    for result in results:
        corpus = result.get("corpus_name", "unknown")
        exc = exclusions.get(corpus, set())
        for d in result.get("decisions", []):
            key = d["key"]
            if key in exc:
                continue
            if key not in key_stats:
                key_stats[key] = {"total": 0, "matched": 0}
            key_stats[key]["total"] += 1
            if d.get("matched"):
                key_stats[key]["matched"] += 1

    rows = []
    for key, stats in sorted(key_stats.items()):
        total = stats["total"]
        matched = stats["matched"]
        rows.append({
            "key": key,
            "total": total,
            "matched": matched,
            "recall_pct": round(matched / total * 100, 1) if total else 0.0,
        })
    return rows


def compute_per_corpus_metrics(
    results: Sequence[Dict[str, Any]],
    *,
    excluded_keys_by_corpus: Optional[Dict[str, Set[str]]] = None,
) -> Dict[str, Dict[str, Any]]:
    exclusions = normalize_eval_exclusions(excluded_keys_by_corpus)
    corpus_data: Dict[str, List[Dict[str, Any]]] = {}
    for r in results:
        corpus = r.get("corpus_name", "unknown")
        corpus_data.setdefault(corpus, []).append(r)

    summaries: Dict[str, Dict[str, Any]] = {}
    for corpus, corpus_results in corpus_data.items():
        exc = exclusions.get(corpus, set())
        docs = len(corpus_results)
        gt_keys = sum(
            sum(1 for d in r.get("decisions", []) if d["key"] not in exc)
            for r in corpus_results
        )
        matched_keys = sum(
            sum(
                1
                for d in r.get("decisions", [])
                if d["key"] not in exc and d.get("matched")
            )
            for r in corpus_results
        )
        strict = sum(r.get("strict_match_count", 0) for r in corpus_results)
        fuzzy = sum(r.get("fuzzy_match_count", 0) for r in corpus_results)
        summaries[corpus] = {
            "docs": docs,
            "gt_keys": gt_keys,
            "matched_keys": matched_keys,
            "key_recall_pct": round(matched_keys / gt_keys * 100, 1) if gt_keys else 0.0,
            "strict_matches": strict,
            "fuzzy_matches": fuzzy,
        }
    return summaries


def categorize_failure(reason: str) -> str:
    reason_lower = reason.lower()
    if "missing" in reason_lower or "omitted" in reason_lower:
        return "missing_from_ocr"
    if "threshold" in reason_lower:
        return "below_threshold"
    return "other"


def compute_failure_analysis(
    results: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    failures: List[Dict[str, Any]] = []
    for r in results:
        doc_id = r.get("doc_id", "unknown")
        corpus = r.get("corpus_name", "unknown")
        for key in r.get("unmatched_keys", []):
            reason = r.get("unmatched_reasons", {}).get(key, "")
            failures.append({
                "doc_id": doc_id,
                "corpus": corpus,
                "key": key,
                "reason": reason,
                "category": categorize_failure(reason),
            })
    return failures


def compute_strategy_per_key(
    results: Sequence[Dict[str, Any]],
) -> Dict[str, Dict[str, int]]:
    key_strategies: Dict[str, Dict[str, int]] = {}
    for r in results:
        for d in r.get("decisions", []):
            if not d.get("matched"):
                continue
            key = d["key"]
            chosen = d.get("chosen_candidate", {})
            strategy = chosen.get("strategy", "unknown") if chosen else "unknown"
            key_strategies.setdefault(key, {})
            key_strategies[key][strategy] = key_strategies[key].get(strategy, 0) + 1
    return key_strategies
