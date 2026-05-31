from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from auto_augment.block2.step_pipeline.contracts import ReplacementRecord, Span


PLACEHOLDER_PATTERN = re.compile(r"\{\{[A-Za-z0-9_]+\}\}")


DATE_FORMATS = [
    "%d/%m/%Y",
    "%d/%m/%y",
    "%d-%m-%Y",
    "%d-%m-%y",
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%d.%m.%Y",
    "%d.%m.%y",
]


@dataclass
class ObfuscationResult:
    text: str
    records: List[ReplacementRecord] = field(default_factory=list)
    unmatched_keys: List[str] = field(default_factory=list)
    unmatched_reasons: Dict[str, str] = field(default_factory=dict)

    def to_record(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "records": [record.to_record() for record in self.records],
            "unmatched_keys": list(self.unmatched_keys),
            "unmatched_reasons": dict(self.unmatched_reasons),
        }


def json_value_to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float, Decimal)):
        return str(value)
    return str(value).strip()


def placeholder_for(key: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_]", "_", key.strip())
    return f"{{{{{safe}}}}}"


def normalize_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def parse_date(text: str) -> Optional[datetime]:
    value = text.strip()
    if not value:
        return None
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    return None


def date_variants(text: str) -> List[str]:
    dt = parse_date(text)
    if dt is None:
        return []
    variants = {
        dt.strftime("%d/%m/%Y"),
        dt.strftime("%d/%m/%y"),
        dt.strftime("%d-%m-%Y"),
        dt.strftime("%d-%m-%y"),
        dt.strftime("%Y-%m-%d"),
        dt.strftime("%Y/%m/%d"),
        dt.strftime("%d.%m.%Y"),
        dt.strftime("%d.%m.%y"),
    }
    return sorted(variants, key=lambda item: (-len(item), item))


def is_numeric_value(value: Any) -> bool:
    if isinstance(value, (int, float, Decimal)):
        return True
    if not isinstance(value, str):
        return False
    compact = value.strip().replace(" ", "")
    if not compact:
        return False
    return bool(re.fullmatch(r"[+-]?[0-9][0-9,\.]*", compact))


def numeric_variants(value: Any) -> List[str]:
    text = json_value_to_text(value)
    if not text:
        return []

    compact = text.replace(" ", "")
    decimal_input = compact.replace(",", ".")
    try:
        dec = Decimal(decimal_input)
    except InvalidOperation:
        return [text]

    value_two = f"{dec:.2f}"
    integer_part, frac_part = value_two.split(".")

    grouped_space = f"{int(integer_part):,}".replace(",", " ")
    grouped_dot = f"{int(integer_part):,}".replace(",", ".")

    variants = {
        text,
        value_two,
        f"{integer_part},{frac_part}",
        f"{grouped_space},{frac_part}",
        f"{grouped_dot},{frac_part}",
        f"{grouped_space}.{frac_part}",
        f"{grouped_dot}.{frac_part}",
    }
    return sorted(
        {item.strip() for item in variants if item.strip()},
        key=lambda item: (-len(item), item),
    )


def boundary_ok(text: str, start: int, end: int) -> bool:
    left = text[start - 1] if start > 0 else " "
    right = text[end] if end < len(text) else " "
    if left.isalnum() and text[start].isalnum():
        return False
    if end < len(text) and right.isalnum() and text[end - 1].isalnum():
        return False
    return True


DATE_PREFIX_TOKENS = {"le", "de", "du", "au"}


def date_boundary_ok(text: str, start: int, end: int) -> bool:
    """Allow dates glued to short French prefixes like `le03/01/2025`."""
    right = text[end] if end < len(text) else " "
    if end < len(text) and right.isalnum() and text[end - 1].isalnum():
        return False
    if start == 0:
        return True

    left = text[start - 1]
    if not left.isalnum():
        return True

    prefix_start = start - 1
    while prefix_start > 0 and text[prefix_start - 1].isalpha():
        prefix_start -= 1
    prefix = text[prefix_start:start].casefold()
    return prefix in DATE_PREFIX_TOKENS


def overlap(span_a: Span, span_b: Span) -> bool:
    return span_a[0] < span_b[1] and span_b[0] < span_a[1]


def span_overlaps_any(span: Span, spans: Sequence[Span]) -> bool:
    return any(overlap(span, other) for other in spans)


def collect_literal_spans(
    text: str,
    literal: str,
    occupied: Sequence[Span],
    *,
    ignore_case: bool = True,
    boundary_checker=boundary_ok,
) -> List[Span]:
    if not literal:
        return []
    flags = re.IGNORECASE if ignore_case else 0
    pattern = re.compile(re.escape(literal), flags=flags)
    spans: List[Span] = []
    for match in pattern.finditer(text):
        span = (match.start(), match.end())
        if span_overlaps_any(span, occupied):
            continue
        if not boundary_checker(text, span[0], span[1]):
            continue
        spans.append(span)
    return spans


def collect_whitespace_spans(
    text: str, canonical: str, occupied: Sequence[Span]
) -> List[Span]:
    parts = [re.escape(part) for part in canonical.split() if part]
    if len(parts) <= 1:
        return []
    pattern = re.compile(r"\\b" + r"\\s+".join(parts) + r"\\b", flags=re.IGNORECASE)
    spans: List[Span] = []
    for match in pattern.finditer(text):
        span = (match.start(), match.end())
        if span_overlaps_any(span, occupied):
            continue
        spans.append(span)
    return spans


def apply_spans(text: str, spans: Sequence[Span], replacement: str) -> str:
    out = text
    for start, end in sorted(spans, key=lambda item: item[0], reverse=True):
        out = out[:start] + replacement + out[end:]
    return out


def choose_match_spans(
    text: str,
    canonical_value: str,
    raw_value: Any,
    occupied: Sequence[Span],
) -> Tuple[str, List[Span], str, float]:
    exact = collect_literal_spans(text, canonical_value, occupied)
    if exact:
        matched = text[exact[0][0] : exact[0][1]]
        return ("exact", exact, matched, 1.0)

    whitespace = collect_whitespace_spans(text, canonical_value, occupied)
    if whitespace:
        matched = text[whitespace[0][0] : whitespace[0][1]]
        return ("whitespace", whitespace, matched, 0.97)

    for variant in date_variants(canonical_value):
        date_spans = collect_literal_spans(
            text,
            variant,
            occupied,
            boundary_checker=date_boundary_ok,
        )
        if date_spans:
            matched = text[date_spans[0][0] : date_spans[0][1]]
            return ("date_variant", date_spans, matched, 0.95)

    if is_numeric_value(raw_value):
        for variant in numeric_variants(raw_value):
            num_spans = collect_literal_spans(text, variant, occupied)
            if num_spans:
                matched = text[num_spans[0][0] : num_spans[0][1]]
                return ("numeric_variant", num_spans, matched, 0.93)

    return ("unmatched", [], "", 0.0)


def obfuscate_gt_values(
    raw_text: str,
    gt: Dict[str, Any],
    *,
    target_keys: Optional[Iterable[str]] = None,
) -> ObfuscationResult:
    keys = list(target_keys) if target_keys is not None else list(gt.keys())
    ranked = []
    for key in keys:
        canonical = json_value_to_text(gt.get(key))
        if canonical:
            ranked.append((key, canonical, gt.get(key)))

    ranked.sort(key=lambda item: (-len(item[1]), item[0]))

    occupied: List[Span] = []
    text = raw_text
    records: List[ReplacementRecord] = []
    unmatched_keys: List[str] = []
    unmatched_reasons: Dict[str, str] = {}

    for key, canonical_value, raw_value in ranked:
        strategy, spans, matched_text, confidence = choose_match_spans(
            text,
            canonical_value,
            raw_value,
            occupied,
        )
        if not spans:
            unmatched_keys.append(key)
            unmatched_reasons[key] = (
                "No exact/variant boundary-safe match was found in step02"
            )
            continue

        token = placeholder_for(key)
        text = apply_spans(text, spans, token)
        occupied.extend(spans)
        records.append(
            ReplacementRecord(
                key=key,
                placeholder=token,
                canonical_value=canonical_value,
                matched_text=matched_text,
                strategy=strategy,
                confidence=confidence,
                positions=list(spans),
            )
        )

    return ObfuscationResult(
        text=text,
        records=records,
        unmatched_keys=unmatched_keys,
        unmatched_reasons=unmatched_reasons,
    )


def replace_first_literal_outside_placeholders(
    text: str,
    literal: str,
    replacement: str,
    *,
    ignore_case: bool = True,
    boundary_checker=boundary_ok,
) -> Tuple[str, Optional[Span]]:
    if not literal:
        return text, None

    flags = re.IGNORECASE if ignore_case else 0
    pattern = re.compile(re.escape(literal), flags=flags)
    placeholder_spans = [
        (m.start(), m.end()) for m in PLACEHOLDER_PATTERN.finditer(text)
    ]

    for match in pattern.finditer(text):
        span = (match.start(), match.end())
        if span_overlaps_any(span, placeholder_spans):
            continue
        if not boundary_checker(text, span[0], span[1]):
            continue
        out = text[: span[0]] + replacement + text[span[1] :]
        return out, span
    return text, None


def replace_first_matching_literal_outside_placeholders(
    text: str,
    literals: Sequence[str],
    replacement: str,
    *,
    ignore_case: bool = True,
    boundary_checker=boundary_ok,
) -> Tuple[str, Optional[Span], Optional[str]]:
    for literal in literals:
        updated, span = replace_first_literal_outside_placeholders(
            text,
            literal,
            replacement,
            ignore_case=ignore_case,
            boundary_checker=boundary_checker,
        )
        if span is not None:
            return updated, span, literal
    return text, None, None
