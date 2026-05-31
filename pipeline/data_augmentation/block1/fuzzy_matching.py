from __future__ import annotations

from typing import Dict, List

from rapidfuzz import fuzz

from pipeline.data_augmentation.block1.contracts import MatchCandidate, Span
from pipeline.data_augmentation.block1.normalization import (
    boundary_ok,
    normalize_for_fuzzy,
    span_overlaps_any,
    tokenize_segments,
)


def fuzzy_window_sizes(target_token_count: int) -> range:
    lower = max(1, target_token_count - 2)
    upper = max(lower, target_token_count + 3)
    return range(lower, upper + 1)


def fuzzy_components(target_norm: str, segment_norm: str) -> Dict[str, float]:
    ratio = float(fuzz.ratio(target_norm, segment_norm))
    partial = float(fuzz.partial_ratio(target_norm, segment_norm))
    token_set = float(fuzz.token_set_ratio(target_norm, segment_norm))
    weighted = ratio * 0.50 + partial * 0.20 + token_set * 0.30
    return {
        "ratio": ratio,
        "partial_ratio": partial,
        "token_set_ratio": token_set,
        "weighted": weighted,
    }


def search_fuzzy_candidates(
    text: str,
    value: str,
    occupied: List[Span],
    *,
    top_k: int = 6,
    acceptance_threshold: float = 84.0,
    min_ratio: float = 66.0,
    min_token_set_ratio: float = 72.0,
) -> List[MatchCandidate]:
    target_norm = normalize_for_fuzzy(value)
    target_tokens = target_norm.split()
    if not target_tokens:
        return []

    raw_tokens = tokenize_segments(text)
    candidate_map: Dict[tuple[int, int], MatchCandidate] = {}
    target_compact_len = len(target_norm.replace(" ", ""))

    for window_size in fuzzy_window_sizes(len(target_tokens)):
        for start_idx in range(0, len(raw_tokens) - window_size + 1):
            start = raw_tokens[start_idx][0]
            end = raw_tokens[start_idx + window_size - 1][1]
            if span_overlaps_any(start, end, occupied) or not boundary_ok(
                text, start, end
            ):
                continue

            matched_text = text[start:end]
            normalized_text = normalize_for_fuzzy(matched_text)
            if not normalized_text:
                continue

            compact_len = len(normalized_text.replace(" ", ""))
            if compact_len < max(4, int(target_compact_len * 0.55)):
                continue
            if compact_len > max(8, int(target_compact_len * 1.8)):
                continue

            metrics = fuzzy_components(target_norm, normalized_text)
            accepted = (
                metrics["weighted"] >= acceptance_threshold
                and metrics["ratio"] >= min_ratio
                and metrics["token_set_ratio"] >= min_token_set_ratio
            )
            reason = (
                f"ratio={metrics['ratio']:.1f}, partial={metrics['partial_ratio']:.1f}, "
                f"token_set={metrics['token_set_ratio']:.1f}, weighted={metrics['weighted']:.1f}, "
                f"gates(w={acceptance_threshold:.1f}, r={min_ratio:.1f}, t={min_token_set_ratio:.1f})"
            )
            candidate = MatchCandidate(
                strategy="fuzzy",
                match_family="fuzzy",
                score=metrics["weighted"],
                start=start,
                end=end,
                matched_text=matched_text,
                normalized_text=normalized_text,
                reason=reason,
                accepted=accepted,
            )
            key = (start, end)
            previous = candidate_map.get(key)
            if previous is None or candidate.score > previous.score:
                candidate_map[key] = candidate

    candidates = sorted(
        candidate_map.values(),
        key=lambda item: (
            0 if item.accepted else 1,
            -item.score,
            abs(len(item.normalized_text) - len(target_norm)),
            item.start,
        ),
    )
    return candidates[:top_k]
