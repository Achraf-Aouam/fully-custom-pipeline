"""Enhanced evaluation metrics for multi-corpus pipeline analysis.

Provides per-key, per-corpus, and cross-corpus metrics, failure analysis,
and precision estimation from template diffs.
"""

from __future__ import annotations

from collections import defaultdict
import re
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd


PLACEHOLDER_PATTERN = re.compile(r"\{\{([A-Za-z0-9_]+)\}\}")
DEFAULT_EVAL_EXCLUDED_KEYS_BY_CORPUS: Dict[str, Set[str]] = {"vehicle": {"category"}}


def infer_corpus_name(doc_id: str) -> str:
    return doc_id.split("_")[0] if "_" in doc_id else "order"


def normalize_eval_exclusions(
    exclude_keys_by_corpus: Optional[Dict[str, Set[str]]],
) -> Dict[str, Set[str]]:
    source = (
        DEFAULT_EVAL_EXCLUDED_KEYS_BY_CORPUS
        if exclude_keys_by_corpus is None
        else exclude_keys_by_corpus
    )
    normalized: Dict[str, Set[str]] = {}
    for corpus, keys in source.items():
        normalized[corpus.casefold()] = {key for key in keys}
    return normalized


def keys_excluded_for_doc(
    doc_id: str,
    exclusions: Dict[str, Set[str]],
) -> Set[str]:
    corpus = infer_corpus_name(doc_id).casefold()
    excluded = set(exclusions.get(corpus, set()))
    excluded.update(exclusions.get("*", set()))
    return excluded


def filtered_decisions_for_result(
    result: Dict[str, Any],
    exclusions: Dict[str, Set[str]],
) -> List[Dict[str, Any]]:
    excluded = keys_excluded_for_doc(result.get("doc_id", ""), exclusions)
    return [
        decision
        for decision in result["decisions"]
        if decision.get("key") not in excluded
    ]


def count_placeholders(text: str, excluded_keys: Set[str]) -> int:
    return sum(
        1
        for match in PLACEHOLDER_PATTERN.finditer(text)
        if match.group(1) not in excluded_keys
    )


# ---------------------------------------------------------------------------
# Per-key metrics
# ---------------------------------------------------------------------------


def compute_per_key_metrics(
    results: List[Dict[str, Any]],
    exclude_keys_by_corpus: Optional[Dict[str, Set[str]]] = None,
) -> pd.DataFrame:
    """For each GT key across all documents, compute match success rate.

    Returns a DataFrame with columns:
        key, total_docs, matched_docs, match_rate,
        dominant_strategy, avg_confidence, unmatched_doc_ids
    """
    key_stats: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {
            "total": 0,
            "matched": 0,
            "strategies": defaultdict(int),
            "scores": [],
            "unmatched_doc_ids": [],
        }
    )
    exclusions = normalize_eval_exclusions(exclude_keys_by_corpus)

    for result in results:
        for decision in filtered_decisions_for_result(result, exclusions):
            key = decision["key"]
            stats = key_stats[key]
            stats["total"] += 1
            if decision["matched"]:
                stats["matched"] += 1
                chosen = decision["chosen_candidate"]
                if chosen:
                    stats["strategies"][chosen["strategy"]] += 1
                    stats["scores"].append(chosen["score"])
            else:
                stats["unmatched_doc_ids"].append(result["doc_id"])

    rows = []
    for key, stats in sorted(key_stats.items()):
        strategies = stats["strategies"]
        dominant = max(strategies, key=strategies.get) if strategies else None
        scores = stats["scores"]
        rows.append(
            {
                "key": key,
                "total_docs": stats["total"],
                "matched_docs": stats["matched"],
                "match_rate": (
                    round(stats["matched"] / stats["total"] * 100, 1)
                    if stats["total"] > 0
                    else 0
                ),
                "dominant_strategy": dominant,
                "avg_confidence": (
                    round(sum(scores) / len(scores), 1) if scores else None
                ),
                "unmatched_doc_ids": ", ".join(stats["unmatched_doc_ids"]) or "-",
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "key",
                "total_docs",
                "matched_docs",
                "match_rate",
                "dominant_strategy",
                "avg_confidence",
                "unmatched_doc_ids",
            ]
        )

    return pd.DataFrame(rows).sort_values("match_rate", ascending=True)


# ---------------------------------------------------------------------------
# Per-corpus metrics
# ---------------------------------------------------------------------------


def compute_per_corpus_metrics(
    corpus_results: Dict[str, Tuple[List[Dict[str, Any]], Dict[str, Any]]],
    exclude_keys_by_corpus: Optional[Dict[str, Set[str]]] = None,
) -> pd.DataFrame:
    """Aggregate metrics per corpus for side-by-side comparison.

    Args:
        corpus_results: {corpus_name: (results_list, summary_dict)}
    """
    rows = []
    exclusions = normalize_eval_exclusions(exclude_keys_by_corpus)
    for corpus_name, (results, summary) in corpus_results.items():
        total_keys = 0
        matched_keys = 0
        matched_occ = 0
        expected_occ = 0
        strict_matches = 0
        fuzzy_matches = 0
        docs_with_unmatched = 0
        scores: List[float] = []

        for result in results:
            excluded = keys_excluded_for_doc(result.get("doc_id", ""), exclusions)
            filtered_decisions = filtered_decisions_for_result(result, exclusions)
            matched_decisions = [d for d in filtered_decisions if d["matched"]]

            total_keys += len(filtered_decisions)
            matched_keys += len(matched_decisions)
            matched_occ += sum(d.get("occurrences", 0) for d in matched_decisions)
            expected_occ += count_placeholders(
                result.get("template_text", ""), excluded
            )
            docs_with_unmatched += (
                1 if any(not d["matched"] for d in filtered_decisions) else 0
            )

            for decision in matched_decisions:
                chosen = decision.get("chosen_candidate")
                if not chosen:
                    continue
                if chosen.get("match_family") == "strict":
                    strict_matches += 1
                else:
                    fuzzy_matches += 1
                if chosen.get("score") is not None:
                    scores.append(float(chosen["score"]))

        key_recall = round(matched_keys / total_keys * 100, 1) if total_keys > 0 else 0

        docs_total = summary.get("docs_processed", len(results))
        docs_ok = summary.get("docs_validation_ok", 0)
        occ_recall = (
            round(matched_occ / expected_occ * 100, 1) if expected_occ > 0 else 0
        )
        avg_score = round(sum(scores) / len(scores), 1) if scores else 0

        rows.append(
            {
                "corpus": corpus_name,
                "docs": docs_total,
                "gt_keys": total_keys,
                "matched_keys": matched_keys,
                "key_recall_%": key_recall,
                "occ_recall_%": occ_recall,
                "docs_with_unmatched": docs_with_unmatched,
                "avg_confidence": avg_score,
                "strict_matches": strict_matches,
                "fuzzy_matches": fuzzy_matches,
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Failure analysis
# ---------------------------------------------------------------------------

FAILURE_CATEGORIES = {
    "no_candidate": "Value not found in OCR text at all",
    "below_threshold": "Fuzzy candidates found but below acceptance threshold",
    "boundary_blocked": "Match found but blocked by word-boundary protection",
    "format_mismatch": "Value likely present but in different format (numeric, date)",
}


def categorize_failure(decision: Dict[str, Any], raw_text: str) -> str:
    """Categorize why a GT key failed to match."""
    reason = decision.get("unmatched_reason", "") or ""
    candidates = decision.get("all_candidates", [])
    canonical = decision.get("canonical_value", "")

    if not candidates:
        # Check if the canonical value appears as substring
        if canonical and canonical.lower() in raw_text.lower():
            return "boundary_blocked"
        return "no_candidate"

    best = max(candidates, key=lambda c: c.get("score", 0))
    if best.get("score", 0) > 0 and not best.get("accepted", False):
        return "below_threshold"

    return "no_candidate"


def compute_failure_analysis(
    results: List[Dict[str, Any]],
    exclude_keys_by_corpus: Optional[Dict[str, Set[str]]] = None,
) -> pd.DataFrame:
    """Categorize all matching failures across all documents."""
    rows = []
    exclusions = normalize_eval_exclusions(exclude_keys_by_corpus)
    for result in results:
        for decision in filtered_decisions_for_result(result, exclusions):
            if not decision["matched"]:
                category = categorize_failure(decision, result.get("raw_text", ""))
                rows.append(
                    {
                        "doc_id": result["doc_id"],
                        "corpus": infer_corpus_name(result.get("doc_id", "")),
                        "key": decision["key"],
                        "canonical_value": decision["canonical_value"][:60],
                        "failure_category": category,
                        "failure_description": FAILURE_CATEGORIES.get(
                            category, "Unknown"
                        ),
                        "reason": decision.get("unmatched_reason", "-"),
                    }
                )

    if not rows:
        return pd.DataFrame(
            columns=[
                "doc_id",
                "corpus",
                "key",
                "canonical_value",
                "failure_category",
                "failure_description",
                "reason",
            ]
        )

    return pd.DataFrame(rows).sort_values(["failure_category", "corpus", "key"])


# ---------------------------------------------------------------------------
# Precision from template diff
# ---------------------------------------------------------------------------


def compute_precision_metrics(
    results: List[Dict[str, Any]],
    exclude_keys_by_corpus: Optional[Dict[str, Set[str]]] = None,
) -> pd.DataFrame:
    """Estimate precision by comparing our replacements against expected templates.

    A 'deleted_our_key' in the validation means we placed a placeholder that
    doesn't appear in the expected template -> potential false positive.
    """
    rows = []
    exclusions = normalize_eval_exclusions(exclude_keys_by_corpus)
    for result in results:
        validation = result.get("validation", {})
        if validation.get("status") == "no_template":
            continue

        excluded = keys_excluded_for_doc(result.get("doc_id", ""), exclusions)
        our_count = count_placeholders(result.get("reconstructed_text", ""), excluded)
        expected_count = count_placeholders(result.get("template_text", ""), excluded)
        deleted_keys = [
            key for key in validation.get("deleted_our_keys", []) if key not in excluded
        ]
        inserted_keys = [
            key
            for key in validation.get("inserted_expected_keys", [])
            if key not in excluded
        ]
        deleted_count = len(deleted_keys)
        correct = our_count - deleted_count

        precision = round(correct / our_count * 100, 1) if our_count > 0 else 100.0
        rows.append(
            {
                "doc_id": result["doc_id"],
                "our_placeholders": our_count,
                "expected_placeholders": expected_count,
                "correct_placeholders": correct,
                "false_positives": deleted_count,
                "extra_in_expected": len(inserted_keys),
                "precision_%": precision,
                "deleted_keys": ", ".join(deleted_keys) or "-",
            }
        )

    return pd.DataFrame(rows) if rows else pd.DataFrame()


# ---------------------------------------------------------------------------
# Strategy distribution per key
# ---------------------------------------------------------------------------


def compute_strategy_per_key(
    results: List[Dict[str, Any]],
    exclude_keys_by_corpus: Optional[Dict[str, Set[str]]] = None,
) -> pd.DataFrame:
    """Which keys consistently need fuzzy matching? Those keys are fragile."""
    key_strategies: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    exclusions = normalize_eval_exclusions(exclude_keys_by_corpus)

    for result in results:
        for decision in filtered_decisions_for_result(result, exclusions):
            if decision["matched"]:
                chosen = decision["chosen_candidate"]
                if chosen:
                    key_strategies[decision["key"]][chosen["strategy"]] += 1
            else:
                key_strategies[decision["key"]]["unmatched"] += 1

    rows = []
    for key, strategies in sorted(key_strategies.items()):
        total = sum(strategies.values())
        row = {"key": key, "total": total}
        for strategy in [
            "exact",
            "whitespace",
            "date_variant",
            "numeric_variant",
            "fuzzy",
            "unmatched",
        ]:
            count = strategies.get(strategy, 0)
            row[strategy] = count
            row[f"{strategy}_%"] = round(count / total * 100, 1) if total > 0 else 0
        rows.append(row)

    return (
        pd.DataFrame(rows).sort_values("fuzzy_%", ascending=False)
        if rows
        else pd.DataFrame()
    )


# ---------------------------------------------------------------------------
# Corpus-level doc breakdown
# ---------------------------------------------------------------------------


def compute_doc_breakdown(
    results: List[Dict[str, Any]],
    exclude_keys_by_corpus: Optional[Dict[str, Set[str]]] = None,
) -> pd.DataFrame:
    """Per-document metrics table with colors for quality."""
    rows = []
    exclusions = normalize_eval_exclusions(exclude_keys_by_corpus)
    for result in results:
        filtered_decisions = filtered_decisions_for_result(result, exclusions)
        total = len(filtered_decisions)
        matched = sum(1 for decision in filtered_decisions if decision["matched"])
        strict = 0
        fuzzy = 0
        unmatched_keys: List[str] = []
        for decision in filtered_decisions:
            if not decision["matched"]:
                unmatched_keys.append(decision["key"])
                continue
            chosen = decision.get("chosen_candidate")
            if chosen and chosen.get("match_family") == "strict":
                strict += 1
            elif chosen:
                fuzzy += 1

        recall = round(matched / total * 100, 1) if total > 0 else 0
        rows.append(
            {
                "doc_id": result["doc_id"],
                "gt_keys": total,
                "matched": matched,
                "recall_%": recall,
                "strict": strict,
                "fuzzy": fuzzy,
                "unmatched": ", ".join(unmatched_keys) or "-",
                "validation": result["validation"]["status"],
                "val_ratio": (
                    round(result["validation"]["ratio"], 3)
                    if result["validation"]["ratio"]
                    else 0
                ),
            }
        )

    return pd.DataFrame(rows).sort_values("recall_%", ascending=True)
