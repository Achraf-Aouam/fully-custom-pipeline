from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Dict, List, Sequence, Tuple

from auto_augment.block2.step_pipeline.contracts import (
    ExtraPlaceholderInference,
    ReplacementRecord,
    Span,
)
from auto_augment.block2.step_pipeline.step02_obfuscation import (
    PLACEHOLDER_PATTERN,
    apply_spans,
    parse_date,
    placeholder_for,
)


TAG_PATTERN = re.compile(r"<[^>]+>")
EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_PATTERN = re.compile(
    r"(?:(?:\+212|\(\s*212\s*\)|0)\s*[5-7](?:[\s./-]?\d){8,13})"
)
DATE_PATTERNS = (
    re.compile(r"\b\d{1,2}[\/\-.]\d{1,2}[\/\-.]\d{2,4}\b"),
    re.compile(r"\b\d{4}[\/\-.]\d{1,2}[\/\-.]\d{1,2}\b"),
)
ANCHORED_CODE_PATTERNS: Sequence[Tuple[str, re.Pattern[str]]] = (
    (
        "code",
        re.compile(r"\bOF\b\s*([A-Z0-9][A-Z0-9\-/]{2,20})", flags=re.IGNORECASE),
    ),
    (
        "code",
        re.compile(
            r"\b(?:ICE|CNSS|R\.C|I\.F|PATENTE)\b\s*[:\-]?\s*([A-Z0-9]{4,20})",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "code",
        re.compile(
            r"\b(?:BLN|NLC)\b\s*[:\-]?\s*([A-Z0-9][A-Z0-9\-]{2,20})",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "code",
        re.compile(
            r"\bCOMPTE\s*N\b\s*[:\-]?\s*([0-9][0-9 ]{5,24}[0-9])",
            flags=re.IGNORECASE,
        ),
    ),
)

STATIC_LITERALS = {"dhs", "dh", "mad", "eur", "usd", "maroc", "moroc"}
TYPE_TO_BASE = {
    "date": "date_extra",
    "phone": "phone_extra",
    "email": "email_extra",
    "code": "code_extra",
    "amount": "amount_extra",
}


def _protected_spans(text: str) -> List[Span]:
    spans = [(m.start(), m.end()) for m in PLACEHOLDER_PATTERN.finditer(text)]
    spans.extend((m.start(), m.end()) for m in TAG_PATTERN.finditer(text))
    return sorted(spans, key=lambda item: (item[0], item[1]))


def _blank_spans(text: str, spans: Sequence[Span]) -> str:
    chars = list(text)
    for start, end in spans:
        chars[start:end] = [" "] * (end - start)
    return "".join(chars)


def _span_overlaps(span: Span, spans: Sequence[Span]) -> bool:
    return any(span[0] < other[1] and other[0] < span[1] for other in spans)


def _normalize_candidate_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _is_static_literal(value: str) -> bool:
    compact = _normalize_candidate_text(value).casefold()
    return compact in STATIC_LITERALS


def _is_html_attribute_value(text: str, span: Span) -> bool:
    start, end = span
    left = text.rfind("<", 0, start)
    right = text.find(">", end)
    if left == -1 or right == -1:
        return False
    fragment = text[left:right]
    return "=" in fragment


def _is_low_utility(value: str, *, value_type: str) -> bool:
    normalized = _normalize_candidate_text(value)
    if not normalized:
        return True
    if _is_static_literal(normalized):
        return True
    if len(normalized) < 4 and value_type not in {"date"}:
        return True
    if len(normalized.split()) > 6:
        return True
    if normalized.casefold() in {"reference", "facture", "date", "ice", "cnss"}:
        return True
    return False


def _contains_markup(value: str) -> bool:
    return "<" in value or ">" in value or "{{" in value or "}}" in value


def _candidate_detail(
    *,
    value_type: str,
    utility_score: float,
    occurrences: int,
    reason: str,
) -> Dict[str, Any]:
    consistent = occurrences > 1
    return {
        "type": value_type,
        "description": f"Structured {value_type} candidate detected deterministically",
        "source": "step03_structured",
        "generation_policy": "generate",
        "variability_class": (
            "document_consistent" if consistent else "single_occurrence_variable"
        ),
        "utility_score": round(max(0.0, min(1.0, utility_score)), 2),
        "keep_static": False,
        "risk_flags": [],
        "reason": reason,
    }


def _materialize_candidates(
    template_text: str,
    raw_candidates: Sequence[Tuple[str, Span, str, float, str]],
) -> Tuple[List[ExtraPlaceholderInference], Dict[str, Dict[str, Any]]]:
    grouped: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for value_type, span, value, utility_score, reason in raw_candidates:
        normalized = _normalize_candidate_text(value)
        key = (value_type, normalized.casefold())
        payload = grouped.setdefault(
            key,
            {
                "value_type": value_type,
                "value": normalized,
                "spans": [],
                "utility_score": utility_score,
                "reason": reason,
            },
        )
        payload["spans"].append(span)
        payload["utility_score"] = max(payload["utility_score"], utility_score)

    counts: Dict[str, int] = defaultdict(int)
    inferences: List[ExtraPlaceholderInference] = []
    details_by_name: Dict[str, Dict[str, Any]] = {}

    for payload in grouped.values():
        base = TYPE_TO_BASE.get(payload["value_type"], "entity_extra")
        counts[base] += 1
        name = f"{base}_{counts[base]}"
        occurrences = len(payload["spans"])
        inferences.append(
            ExtraPlaceholderInference(
                text=payload["value"],
                name=name,
                value_type=payload["value_type"],
                confidence=payload["utility_score"],
                description=f"Structured {payload['value_type']} candidate",
                rules=[],
                reason=payload["reason"],
                provider="structured_regex",
                source_step="step03_structured",
            )
        )
        details_by_name[name] = _candidate_detail(
            value_type=payload["value_type"],
            utility_score=payload["utility_score"],
            occurrences=occurrences,
            reason=payload["reason"],
        )

    return inferences, details_by_name


def infer_structured_extra_placeholders(
    template_text: str,
    *,
    gt_keys: Sequence[str],
) -> Tuple[List[ExtraPlaceholderInference], Dict[str, Any]]:
    protected = _protected_spans(template_text)
    scan_text = _blank_spans(template_text, protected)
    raw_candidates: List[Tuple[str, Span, str, float, str]] = []
    filtered_out = 0

    for pattern in DATE_PATTERNS:
        for match in pattern.finditer(scan_text):
            span = (match.start(), match.end())
            value = _normalize_candidate_text(scan_text[span[0] : span[1]])
            if parse_date(value) is None:
                continue
            if _is_low_utility(value, value_type="date"):
                filtered_out += 1
                continue
            raw_candidates.append(("date", span, value, 0.74, "structured_date"))

    for match in PHONE_PATTERN.finditer(scan_text):
        span = (match.start(), match.end())
        value = _normalize_candidate_text(scan_text[span[0] : span[1]])
        if _contains_markup(template_text[span[0] : span[1]]):
            filtered_out += 1
            continue
        if _is_low_utility(value, value_type="phone"):
            filtered_out += 1
            continue
        raw_candidates.append(("phone", span, value, 0.81, "structured_phone"))

    for match in EMAIL_PATTERN.finditer(scan_text):
        span = (match.start(), match.end())
        value = _normalize_candidate_text(scan_text[span[0] : span[1]])
        if _is_low_utility(value, value_type="email"):
            filtered_out += 1
            continue
        raw_candidates.append(("email", span, value, 0.9, "structured_email"))

    for value_type, pattern in ANCHORED_CODE_PATTERNS:
        for match in pattern.finditer(scan_text):
            span = match.span(1)
            value = _normalize_candidate_text(scan_text[span[0] : span[1]])
            if _is_html_attribute_value(template_text, span):
                filtered_out += 1
                continue
            if _span_overlaps(span, protected):
                filtered_out += 1
                continue
            if _is_low_utility(value, value_type=value_type):
                filtered_out += 1
                continue
            raw_candidates.append((value_type, span, value, 0.86, "anchored_code"))

    inferences, details_by_name = _materialize_candidates(template_text, raw_candidates)
    gt_key_set = {key.casefold() for key in gt_keys}
    filtered = [
        inference for inference in inferences if inference.name.casefold() not in gt_key_set
    ]
    details_by_name = {
        name: details
        for name, details in details_by_name.items()
        if name.casefold() not in gt_key_set
    }

    return filtered, {
        "provider": "structured_extra_sweep",
        "enabled": True,
        "count": len(filtered),
        "filtered_out_count": filtered_out,
        "details_by_name": details_by_name,
        "chunk_reports": [],
    }


def apply_structured_extra_placeholders(
    text: str,
    inferences: Sequence[ExtraPlaceholderInference],
    *,
    source_step: str,
) -> Tuple[str, List[ReplacementRecord], List[Dict[str, Any]]]:
    out = text
    records: List[ReplacementRecord] = []
    details: List[Dict[str, Any]] = []

    for inference in inferences:
        token = placeholder_for(inference.name)
        spans = [
            (match.start(), match.end())
            for match in re.finditer(re.escape(inference.text), out, flags=re.IGNORECASE)
            if not _span_overlaps((match.start(), match.end()), _protected_spans(out))
        ]
        if not spans:
            continue
        out = apply_spans(out, spans, token)
        records.append(
            ReplacementRecord(
                key=inference.name,
                placeholder=token,
                canonical_value=inference.text,
                matched_text=inference.text,
                strategy="structured_extra",
                confidence=inference.confidence,
                positions=list(spans),
                source_step=source_step,
            )
        )
        details.append(
            {
                "name": inference.name,
                "type": inference.value_type,
                "description": inference.description,
                "rules": list(inference.rules),
                "confidence": inference.confidence,
                "source": source_step,
                "generation_policy": "generate",
                "variability_class": (
                    "document_consistent" if len(spans) > 1 else "single_occurrence_variable"
                ),
                "utility_score": round(inference.confidence, 2),
                "keep_static": False,
                "risk_flags": [],
                "reason": inference.reason,
            }
        )

    return out, records, details
