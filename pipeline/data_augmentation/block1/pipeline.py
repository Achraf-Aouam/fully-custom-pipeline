from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pipeline.data_augmentation.block1.contracts import (
    LoadedSample,
    MatchCandidate,
    MatchDecision,
    SamplePaths,
    Span,
)
from pipeline.data_augmentation.block1.normalization import (
    compact_preview,
    is_numeric_value,
    json_value_to_text,
    normalize_for_fuzzy,
    placeholder_for,
    position_to_line_col,
)
from pipeline.data_augmentation.block1.strict_matching import (
    search_compact_candidates,
    search_date_candidates,
    search_exact_candidates,
    search_numeric_candidates,
    search_whitespace_candidates,
)
from pipeline.data_augmentation.block1.fuzzy_matching import search_fuzzy_candidates


STRATEGY_PRIORITY = {
    "exact": 0,
    "whitespace": 1,
    "date_variant": 2,
    "numeric_variant": 3,
    "fuzzy": 4,
}

STRICT_OK_RATIO_THRESHOLD = 0.90
PLACEHOLDER_PATTERN = re.compile(r"\{\{([A-Za-z0-9_]+)\}\}")
MALFORMED_DUPLICATED_SUFFIX_PATTERN = re.compile(
    r"\{\{([A-Za-z0-9_]+)\}\}[A-Za-z0-9_]+\}\}"
)
DEFAULT_FUZZY_GATES_BY_KEY_TYPE: Dict[str, Dict[str, float]] = {
    "name": {
        "weighted_offset": 0.0,
        "min_ratio": 66.0,
        "min_token_set_ratio": 72.0,
    },
    "numeric": {
        "weighted_offset": -2.0,
        "min_ratio": 68.0,
        "min_token_set_ratio": 45.0,
    },
    "short_alnum": {
        "weighted_offset": -1.0,
        "min_ratio": 74.0,
        "min_token_set_ratio": 52.0,
    },
    "address": {
        "weighted_offset": -8.0,
        "min_ratio": 55.0,
        "min_token_set_ratio": 50.0,
    },
    "phone": {
        "weighted_offset": -6.0,
        "min_ratio": 60.0,
        "min_token_set_ratio": 45.0,
    },
}
NUMERIC_KEY_HINTS = (
    "total", "tax", "tva", "montant", "amount", "prix",
)
SHORT_ALNUM_KEY_HINTS = (
    "id", "ref", "code", "numero", "num", "vin", "matricule",
)
ADDRESS_KEY_HINTS = (
    "adresse", "address", "livraison", "ville", "city", "postal",
    "code_postal", "siege", "domicile", "localite",
)
PHONE_KEY_HINTS = (
    "phone", "tel", "telephone", "fax", "mobile", "gsm",
)


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def load_sample_from_paths(sp: SamplePaths) -> LoadedSample:
    raw_text = sp.raw_path.read_text(encoding="utf-8") if sp.raw_path.is_file() else ""
    gt: Dict[str, Any] = {}
    if sp.gt_path.is_file():
        gt = json.loads(sp.gt_path.read_text(encoding="utf-8"))
    template_text = ""
    template_path = sp.template_path or Path("")
    if sp.template_path and sp.template_path.is_file():
        template_text = sp.template_path.read_text(encoding="utf-8")
    return LoadedSample(
        doc_id=sp.doc_id,
        raw_path=sp.raw_path,
        gt_path=sp.gt_path,
        template_path=template_path,
        raw_text=raw_text,
        gt=gt,
        template_text=template_text,
    )


def dump_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def dump_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------------
# Candidate selection helpers
# ---------------------------------------------------------------------------


def summarize_unmatched_reason(candidates: List[MatchCandidate]) -> str:
    if not candidates:
        return (
            "No boundary-safe candidate span was found in the OCR text. "
            "The value is likely missing or omitted by OCR."
        )
    best = max(candidates, key=lambda item: item.score)
    return (
        "Near matches were found but they stayed below the acceptance threshold. "
        f"Best candidate score={best.score:.1f}: '{compact_preview(best.matched_text)}'."
    )


def choose_best_candidate(candidates: List[MatchCandidate]) -> Optional[MatchCandidate]:
    accepted = [candidate for candidate in candidates if candidate.accepted]
    if not accepted:
        return None

    accepted.sort(
        key=lambda item: (
            0 if item.match_family == "strict" else 1,
            STRATEGY_PRIORITY.get(item.strategy, 99),
            -item.score,
            -(item.end - item.start),
            item.start,
        ),
    )
    return accepted[0]


def classify_key_type(key: str, canonical_value: str, raw_gt_value: Any) -> str:
    key_lower = key.casefold()
    if any(hint in key_lower for hint in ADDRESS_KEY_HINTS):
        return "address"
    if any(hint in key_lower for hint in PHONE_KEY_HINTS):
        return "phone"
    if is_numeric_value(raw_gt_value) or any(
        hint in key_lower for hint in NUMERIC_KEY_HINTS
    ):
        return "numeric"

    compact = normalize_for_fuzzy(canonical_value).replace(" ", "")
    has_digit = any(ch.isdigit() for ch in compact)
    has_alpha = any(ch.isalpha() for ch in compact)

    if any(hint in key_lower for hint in SHORT_ALNUM_KEY_HINTS):
        return "short_alnum"
    if has_digit and has_alpha and 3 <= len(compact) <= 14:
        return "short_alnum"
    return "name"


def resolve_fuzzy_gates_for_key_type(
    key_type: str,
    base_threshold: float,
    key_type_fuzzy_gates: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, float]:
    profile = dict(
        DEFAULT_FUZZY_GATES_BY_KEY_TYPE.get(
            key_type, DEFAULT_FUZZY_GATES_BY_KEY_TYPE["name"]
        )
    )
    if key_type_fuzzy_gates and key_type in key_type_fuzzy_gates:
        profile.update(key_type_fuzzy_gates[key_type])

    weighted_threshold = base_threshold + profile.get("weighted_offset", 0.0)
    if "acceptance_threshold" in profile:
        weighted_threshold = float(profile["acceptance_threshold"])

    return {
        "acceptance_threshold": max(75.0, float(weighted_threshold)),
        "min_ratio": float(profile.get("min_ratio", 66.0)),
        "min_token_set_ratio": float(profile.get("min_token_set_ratio", 72.0)),
    }


# ---------------------------------------------------------------------------
# Core matching
# ---------------------------------------------------------------------------


def find_replacement_group(
    text: str,
    key: str,
    canonical_value: str,
    occupied: List[Span],
    *,
    raw_gt_value: Any = None,
    top_k: int = 6,
    fuzzy_acceptance_threshold: float = 84.0,
    key_type_fuzzy_gates: Optional[Dict[str, Dict[str, float]]] = None,
) -> MatchDecision:
    strict_candidates = search_exact_candidates(text, canonical_value, occupied)
    if not strict_candidates:
        strict_candidates = search_whitespace_candidates(
            text, canonical_value, occupied
        )
    if not strict_candidates:
        strict_candidates = search_compact_candidates(
            text, canonical_value, occupied
        )
    if not strict_candidates:
        strict_candidates = search_date_candidates(text, canonical_value, occupied)
    if (
        not strict_candidates
        and raw_gt_value is not None
        and is_numeric_value(raw_gt_value)
    ):
        strict_candidates = search_numeric_candidates(text, raw_gt_value, occupied)

    if strict_candidates:
        chosen = strict_candidates[0]
        return MatchDecision(
            key=key,
            canonical_value=canonical_value,
            chosen_candidate=chosen,
            all_candidates=strict_candidates,
            positions=chosen.positions,
            occurrences=chosen.occurrences,
        )

    key_type = classify_key_type(key, canonical_value, raw_gt_value)
    fuzzy_gates = resolve_fuzzy_gates_for_key_type(
        key_type,
        fuzzy_acceptance_threshold,
        key_type_fuzzy_gates=key_type_fuzzy_gates,
    )
    fuzzy_candidates = search_fuzzy_candidates(
        text,
        canonical_value,
        occupied,
        top_k=top_k,
        acceptance_threshold=fuzzy_gates["acceptance_threshold"],
        min_ratio=fuzzy_gates["min_ratio"],
        min_token_set_ratio=fuzzy_gates["min_token_set_ratio"],
    )
    chosen = choose_best_candidate(fuzzy_candidates)
    if chosen is not None:
        sibling_positions = sorted(
            {
                (candidate.start, candidate.end)
                for candidate in fuzzy_candidates
                if candidate.accepted
                and candidate.normalized_text == chosen.normalized_text
            }
        )
        chosen.positions = sibling_positions or [(chosen.start, chosen.end)]
        chosen.occurrences = len(chosen.positions)
        return MatchDecision(
            key=key,
            canonical_value=canonical_value,
            chosen_candidate=chosen,
            all_candidates=fuzzy_candidates,
            positions=chosen.positions,
            occurrences=chosen.occurrences,
        )

    return MatchDecision(
        key=key,
        canonical_value=canonical_value,
        chosen_candidate=None,
        all_candidates=fuzzy_candidates,
        positions=[],
        occurrences=0,
        unmatched_reason=summarize_unmatched_reason(fuzzy_candidates),
    )


# ---------------------------------------------------------------------------
# Template reconstruction and validation
# ---------------------------------------------------------------------------


def apply_decisions(text: str, decisions: List[MatchDecision]) -> str:
    replacements: List[Tuple[int, int, str]] = []
    for decision in decisions:
        if not decision.chosen_candidate:
            continue
        token = placeholder_for(decision.key)
        for start, end in decision.positions:
            replacements.append((start, end, token))

    replacements.sort(key=lambda item: (item[0], item[1]), reverse=True)
    out = text
    for start, end, token in replacements:
        out = out[:start] + token + out[end:]
    return out


def lint_template_placeholders(text: str, *, limit: int = 10) -> Dict[str, Any]:
    valid_placeholders = list(PLACEHOLDER_PATTERN.finditer(text))
    valid_closer_starts = {match.end() - 2 for match in valid_placeholders}

    issues: List[Dict[str, Any]] = []
    seen_issue_keys: set[tuple[str, int, int]] = set()

    for match in MALFORMED_DUPLICATED_SUFFIX_PATTERN.finditer(text):
        key = ("duplicated_suffix", match.start(), match.end())
        if key in seen_issue_keys:
            continue
        seen_issue_keys.add(key)
        snippet = text[max(0, match.start() - 20) : match.end() + 20]
        issues.append(
            {
                "issue_type": "duplicated_suffix",
                "start": match.start(),
                "end": match.end(),
                "snippet": compact_preview(snippet),
            }
        )

    for match in re.finditer(r"\}\}", text):
        start, end = match.start(), match.end()
        if start in valid_closer_starts:
            continue
        key = ("orphan_closing", start, end)
        if key in seen_issue_keys:
            continue
        seen_issue_keys.add(key)
        snippet = text[max(0, start - 20) : end + 20]
        issues.append(
            {
                "issue_type": "orphan_closing",
                "start": start,
                "end": end,
                "snippet": compact_preview(snippet),
            }
        )

    limited_issues = issues[:limit]
    return {
        "malformed_placeholder_residue_count": len(issues),
        "placeholder_residue_examples": limited_issues,
    }


def extract_gt_stream(text: str, gt_keys: set[str]) -> List[Dict[str, Any]]:
    pattern = re.compile(r"\{\{([A-Za-z0-9_]+)\}\}")
    stream: List[Dict[str, Any]] = []
    for match in pattern.finditer(text):
        key = match.group(1)
        if key in gt_keys:
            line, col = position_to_line_col(text, match.start())
            stream.append(
                {
                    "key": key,
                    "start": match.start(),
                    "end": match.end(),
                    "line": line,
                    "col": col,
                }
            )
    return stream


def compare_gt_streams(
    ours: List[Dict[str, Any]],
    expected: List[Dict[str, Any]],
    *,
    strict_ok_ratio_threshold: float = STRICT_OK_RATIO_THRESHOLD,
) -> Dict[str, Any]:
    ours_keys = [item["key"] for item in ours]
    expected_keys = [item["key"] for item in expected]
    matcher = SequenceMatcher(None, ours_keys, expected_keys)

    equal_pairs: List[Dict[str, Any]] = []
    inserted_expected: List[Dict[str, Any]] = []
    deleted_ours: List[Dict[str, Any]] = []
    replaced_segments: List[Dict[str, Any]] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for our_item, expected_item in zip(ours[i1:i2], expected[j1:j2]):
                equal_pairs.append(
                    {
                        "key": our_item["key"],
                        "our_line": our_item["line"],
                        "our_col": our_item["col"],
                        "expected_line": expected_item["line"],
                        "expected_col": expected_item["col"],
                    }
                )
        elif tag == "insert":
            inserted_expected.extend(expected[j1:j2])
        elif tag == "delete":
            deleted_ours.extend(ours[i1:i2])
        else:
            deleted_ours.extend(ours[i1:i2])
            inserted_expected.extend(expected[j1:j2])
            replaced_segments.append(
                {
                    "our_keys": ours_keys[i1:i2],
                    "expected_keys": expected_keys[j1:j2],
                }
            )

    ratio = matcher.ratio()
    inserted_expected_count = len(inserted_expected)
    return {
        "status": "ok" if not deleted_ours and not replaced_segments else "warn",
        "strict_ok": inserted_expected_count == 0
        and ratio >= strict_ok_ratio_threshold,
        "strict_ok_ratio_threshold": strict_ok_ratio_threshold,
        "ratio": ratio,
        "our_count": len(ours),
        "expected_count": len(expected),
        "equal_count": len(equal_pairs),
        "deleted_our_count": len(deleted_ours),
        "inserted_expected_count": inserted_expected_count,
        "deleted_our_keys": [item["key"] for item in deleted_ours],
        "inserted_expected_keys": [item["key"] for item in inserted_expected],
        "equal_pairs": equal_pairs,
        "replaced_segments": replaced_segments,
    }


# ---------------------------------------------------------------------------
# Document / corpus processing
# ---------------------------------------------------------------------------


def process_document(
    sample: LoadedSample,
    *,
    output_dir: Optional[Path] = None,
    top_k: int = 6,
    fuzzy_acceptance_threshold: float = 84.0,
    key_type_fuzzy_gates: Optional[Dict[str, Dict[str, float]]] = None,
    strict_ok_ratio_threshold: float = STRICT_OK_RATIO_THRESHOLD,
) -> Dict[str, Any]:
    raw = sample.raw_text
    gt = sample.gt
    template = sample.template_text

    gt_items = [
        (key, json_value_to_text(value), value)
        for key, value in gt.items()
        if value is not None and json_value_to_text(value) != ""
    ]
    gt_items.sort(key=lambda item: (-len(item[1]), item[0]))
    gt_keys = {key for key, _, _ in gt_items}

    occupied: List[Span] = []
    decisions: List[MatchDecision] = []
    unmatched_keys: List[str] = []
    unmatched_reasons: Dict[str, str] = {}

    for key, canonical_value, raw_value in gt_items:
        decision = find_replacement_group(
            raw,
            key,
            canonical_value,
            occupied,
            raw_gt_value=raw_value,
            top_k=top_k,
            fuzzy_acceptance_threshold=fuzzy_acceptance_threshold,
            key_type_fuzzy_gates=key_type_fuzzy_gates,
        )
        decisions.append(decision)
        if decision.matched:
            occupied.extend(decision.positions)
            occupied.sort()
        else:
            unmatched_keys.append(key)
            unmatched_reasons[key] = decision.unmatched_reason or "No reason recorded."

    matched_decisions = [decision for decision in decisions if decision.matched]
    reconstructed = apply_decisions(raw, matched_decisions)
    our_stream = extract_gt_stream(reconstructed, gt_keys)

    if template:
        expected_stream = extract_gt_stream(template, gt_keys)
        validation = compare_gt_streams(
            our_stream,
            expected_stream,
            strict_ok_ratio_threshold=strict_ok_ratio_threshold,
        )
    else:
        expected_stream = []
        validation = {
            "status": "no_template",
            "strict_ok": False,
            "strict_ok_ratio_threshold": strict_ok_ratio_threshold,
            "ratio": 0.0,
            "our_count": len(our_stream),
            "expected_count": 0,
            "equal_count": 0,
            "deleted_our_count": 0,
            "inserted_expected_count": 0,
            "deleted_our_keys": [],
            "inserted_expected_keys": [],
            "equal_pairs": [],
            "replaced_segments": [],
        }

    strategy_group_counts: Dict[str, int] = {}
    strategy_occurrence_counts: Dict[str, int] = {}
    strict_match_count = 0
    fuzzy_match_count = 0
    confidence_scores: List[float] = []
    overlap_pruned_count = 0

    for decision in matched_decisions:
        chosen = decision.chosen_candidate
        assert chosen is not None
        confidence_scores.append(chosen.score)
        overlap_pruned_count += int(chosen.diagnostics.get("overlap_pruned_count", 0))
        strategy_group_counts[chosen.strategy] = (
            strategy_group_counts.get(chosen.strategy, 0) + 1
        )
        strategy_occurrence_counts[chosen.strategy] = (
            strategy_occurrence_counts.get(chosen.strategy, 0) + decision.occurrences
        )
        if chosen.match_family == "strict":
            strict_match_count += 1
        else:
            fuzzy_match_count += 1

    lint = lint_template_placeholders(reconstructed)

    result = {
        "doc_id": sample.doc_id,
        "raw_path": str(sample.raw_path),
        "gt_path": str(sample.gt_path),
        "template_path": str(sample.template_path),
        "raw_text": raw,
        "template_text": template,
        "gt": gt,
        "gt_key_count": len(gt_items),
        "matched_key_count": len(matched_decisions),
        "matched_occurrence_count": sum(
            decision.occurrences for decision in matched_decisions
        ),
        "expected_gt_occurrences": len(expected_stream),
        "our_gt_occurrences": len(our_stream),
        "strict_match_count": strict_match_count,
        "fuzzy_match_count": fuzzy_match_count,
        "unmatched_keys": unmatched_keys,
        "unmatched_reasons": unmatched_reasons,
        "strategy_group_counts": strategy_group_counts,
        "strategy_occurrence_counts": strategy_occurrence_counts,
        "validation": validation,
        "decisions": [decision.to_record() for decision in decisions],
        "reconstructed_text": reconstructed,
        "confidence_scores": confidence_scores,
        "diagnostics": {
            "overlap_pruned_count": overlap_pruned_count,
            **lint,
        },
    }

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        dump_text(output_dir / f"{sample.doc_id}_reconstructed.md", reconstructed)
        dump_json(output_dir / f"{sample.doc_id}_decisions.json", result["decisions"])
        dump_json(output_dir / f"{sample.doc_id}_validation.json", validation)

    return result


def process_corpus(
    samples: Sequence[SamplePaths],
    *,
    output_dir: Optional[Path] = None,
    top_k: int = 6,
    fuzzy_acceptance_threshold: float = 84.0,
    key_type_fuzzy_gates: Optional[Dict[str, Dict[str, float]]] = None,
    strict_ok_ratio_threshold: float = STRICT_OK_RATIO_THRESHOLD,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for sample_paths in samples:
        sample = load_sample_from_paths(sample_paths)
        results.append(
            process_document(
                sample,
                output_dir=output_dir,
                top_k=top_k,
                fuzzy_acceptance_threshold=fuzzy_acceptance_threshold,
                key_type_fuzzy_gates=key_type_fuzzy_gates,
                strict_ok_ratio_threshold=strict_ok_ratio_threshold,
            )
        )

    docs_with_template = sum(
        1 for result in results if result["validation"]["status"] != "no_template"
    )
    strict_ok_count = sum(
        1 for result in results if result["validation"].get("strict_ok", False)
    )

    summary = {
        "docs_processed": len(results),
        "docs_with_unmatched_keys": sum(
            1 for result in results if result["unmatched_keys"]
        ),
        "docs_with_template": docs_with_template,
        "docs_validation_ok": sum(
            1 for result in results if result["validation"]["status"] == "ok"
        ),
        "docs_validation_strict_ok": strict_ok_count,
        "docs_validation_strict_ok_rate": (
            round(strict_ok_count / docs_with_template * 100, 1)
            if docs_with_template > 0
            else 0.0
        ),
        "gt_keys_total": sum(result["gt_key_count"] for result in results),
        "gt_keys_matched": sum(result["matched_key_count"] for result in results),
        "gt_occurrences_matched": sum(
            result["matched_occurrence_count"] for result in results
        ),
        "gt_occurrences_expected_in_template": sum(
            result["expected_gt_occurrences"] for result in results
        ),
        "strict_match_count": sum(result["strict_match_count"] for result in results),
        "fuzzy_match_count": sum(result["fuzzy_match_count"] for result in results),
        "strategy_group_counts": {},
        "strategy_occurrence_counts": {},
        "all_confidence_scores": [
            score for result in results for score in result["confidence_scores"]
        ],
        "total_overlap_pruned_count": sum(
            int(result.get("diagnostics", {}).get("overlap_pruned_count", 0))
            for result in results
        ),
        "total_malformed_placeholder_residue_count": sum(
            int(
                result.get("diagnostics", {}).get(
                    "malformed_placeholder_residue_count", 0
                )
            )
            for result in results
        ),
    }

    for result in results:
        for strategy, count in result["strategy_group_counts"].items():
            summary["strategy_group_counts"][strategy] = (
                summary["strategy_group_counts"].get(strategy, 0) + count
            )
        for strategy, count in result["strategy_occurrence_counts"].items():
            summary["strategy_occurrence_counts"][strategy] = (
                summary["strategy_occurrence_counts"].get(strategy, 0) + count
            )

    if output_dir:
        dump_json(output_dir / "summary.json", summary)

    return results, summary
