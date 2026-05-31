from __future__ import annotations

import re
from typing import Any, List, Optional

from pipeline.data_augmentation.block1.contracts import MatchCandidate, Span
from pipeline.data_augmentation.block1.normalization import (
    boundary_ok,
    build_whitespace_pattern,
    date_boundary_ok,
    date_variants,
    normalize_for_fuzzy,
    numeric_variants,
    overlap,
    parse_date,
    span_overlaps_any,
)


def collect_regex_spans(
    text: str,
    pattern: re.Pattern[str],
    occupied: List[Span],
    *,
    boundary_checker=boundary_ok,
) -> List[tuple[int, int, str]]:
    spans: List[tuple[int, int, str]] = []
    for match in pattern.finditer(text):
        start, end = match.start(), match.end()
        if boundary_checker(text, start, end) and not span_overlaps_any(
            start, end, occupied
        ):
            spans.append((start, end, match.group(0)))
    return spans


def build_group_candidate(
    strategy: str,
    match_family: str,
    score: float,
    spans: List[tuple[int, int, str]],
    reason: str,
) -> MatchCandidate | None:
    if not spans:
        return None

    ordered = sorted(spans, key=lambda item: (item[0], item[1]))
    start, end, matched_text = ordered[0]
    return MatchCandidate(
        strategy=strategy,
        match_family=match_family,
        score=score,
        start=start,
        end=end,
        matched_text=matched_text,
        normalized_text=normalize_for_fuzzy(matched_text),
        reason=reason,
        accepted=True,
        positions=[(span_start, span_end) for span_start, span_end, _ in ordered],
    )


def search_exact_candidates(
    text: str,
    value: str,
    occupied: List[Span],
    *,
    boundary_checker=boundary_ok,
) -> List[MatchCandidate]:
    pattern = re.compile(re.escape(value), re.IGNORECASE)
    spans = collect_regex_spans(
        text, pattern, occupied, boundary_checker=boundary_checker,
    )
    candidate = build_group_candidate(
        strategy="exact",
        match_family="strict",
        score=100.0,
        spans=spans,
        reason="Case-insensitive exact surface match.",
    )
    return [candidate] if candidate else []


def search_whitespace_candidates(
    text: str,
    value: str,
    occupied: List[Span],
    *,
    boundary_checker=boundary_ok,
) -> List[MatchCandidate]:
    pattern = re.compile(build_whitespace_pattern(value), re.IGNORECASE)
    spans = collect_regex_spans(
        text, pattern, occupied, boundary_checker=boundary_checker,
    )
    candidate = build_group_candidate(
        strategy="whitespace",
        match_family="strict",
        score=96.0,
        spans=spans,
        reason="Matched after allowing flexible whitespace and punctuation padding.",
    )
    return [candidate] if candidate else []


def search_date_candidates(
    text: str, value: str, occupied: List[Span]
) -> List[MatchCandidate]:
    if parse_date(value) is None:
        return []

    candidates: List[MatchCandidate] = []
    seen_positions: set[Span] = set()
    for variant in date_variants(value):
        exact = search_exact_candidates(
            text, variant, occupied, boundary_checker=date_boundary_ok,
        )
        if exact:
            cand = exact[0]
            new_positions = [pos for pos in cand.positions if pos not in seen_positions]
            if new_positions:
                seen_positions.update(new_positions)
                cand.strategy = "date_variant"
                cand.score = 99.0
                cand.reason = f"Matched date variant '{variant}' exactly."
                if not candidates:
                    candidates.extend(exact)
                else:
                    candidates[0].positions.extend(new_positions)
                    candidates[0].occurrences = len(candidates[0].positions)
            continue

        whitespace = search_whitespace_candidates(
            text, variant, occupied, boundary_checker=date_boundary_ok,
        )
        if whitespace:
            cand = whitespace[0]
            new_positions = [pos for pos in cand.positions if pos not in seen_positions]
            if new_positions:
                seen_positions.update(new_positions)
                cand.strategy = "date_variant"
                cand.score = 98.0
                cand.reason = (
                    f"Matched date variant '{variant}' with whitespace flexibility."
                )
                if not candidates:
                    candidates.extend(whitespace)
                else:
                    candidates[0].positions.extend(new_positions)
                    candidates[0].occurrences = len(candidates[0].positions)

    return candidates


def search_compact_candidates(
    text: str,
    value: str,
    occupied: List[Span],
    *,
    boundary_checker=boundary_ok,
) -> List[MatchCandidate]:
    """Match after collapsing all inner whitespace — catches OCR-fragmented values
    like '0 6 6 1 2 3 4 5 6 7' matching '0661234567'."""
    compact_value = re.sub(r"\s+", "", value)
    if len(compact_value) < 4:
        return []

    # Build a pattern that allows optional whitespace between each character
    pattern_parts = [re.escape(ch) for ch in compact_value]
    pattern = re.compile(r"\s*".join(pattern_parts), re.IGNORECASE)
    spans = collect_regex_spans(
        text, pattern, occupied, boundary_checker=boundary_checker,
    )
    candidate = build_group_candidate(
        strategy="compact",
        match_family="strict",
        score=95.0,
        spans=spans,
        reason="Matched after collapsing whitespace between characters.",
    )
    return [candidate] if candidate else []


def search_numeric_candidates(
    text: str, raw_value: Any, occupied: List[Span]
) -> List[MatchCandidate]:
    """Search for numeric GT values using locale-aware formatting variants."""
    variants = sorted(
        numeric_variants(raw_value),
        key=lambda item: (-len(item), item),
    )
    if not variants:
        return []

    selected_positions: List[Span] = []
    overlap_pruned_count = 0
    matched_variants: List[str] = []

    for variant in variants:
        exact = search_exact_candidates(text, variant, occupied)
        if exact:
            cand = exact[0]
            for position in cand.positions:
                if any(overlap(position, kept) for kept in selected_positions):
                    overlap_pruned_count += 1
                    continue
                selected_positions.append(position)
                matched_variants.append(variant)

    if selected_positions:
        ordered = sorted(selected_positions, key=lambda item: (item[0], item[1]))
        start, end = ordered[0]
        matched_variants = list(dict.fromkeys(matched_variants))
        candidate = MatchCandidate(
            strategy="numeric_variant",
            match_family="strict",
            score=97.0,
            start=start,
            end=end,
            matched_text=text[start:end],
            normalized_text=normalize_for_fuzzy(text[start:end]),
            reason=(
                "Matched numeric variants exactly with overlap-aware pruning. "
                f"Variants={matched_variants}"
            ),
            accepted=True,
            positions=ordered,
            diagnostics={"overlap_pruned_count": overlap_pruned_count},
        )
        return [candidate]
    return []
