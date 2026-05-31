from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from auto_augment.block2.step_pipeline.contracts import (
    ExtraPlaceholderInference,
    MissingKeyInference,
    ReplacementRecord,
)
from auto_augment.block2.step_pipeline.json_parsing import parse_json_loose
from auto_augment.block2.step_pipeline.llm_clients import LightningChatClient
from auto_augment.block2.step_pipeline.prompting import load_prompt
from auto_augment.block2.step_pipeline.step02_obfuscation import (
    PLACEHOLDER_PATTERN,
    apply_spans,
    collect_literal_spans,
    date_boundary_ok,
    date_variants,
    json_value_to_text,
    parse_date,
    placeholder_for,
    replace_first_matching_literal_outside_placeholders,
    replace_first_literal_outside_placeholders,
)


DEFAULT_LOCAL_EXTRA_PROMPT = (
    "Infer variable non-GT placeholders from this partially templated OCR chunk. "
    "Return strict JSON array only."
)
DEFAULT_MISSING_GT_PROMPT = (
    "Recover OCR surface spans for missing GT placeholders. Return strict JSON object."
)


ALLOWED_TYPES = {
    "person_name",
    "organization",
    "location",
    "product",
    "brand",
    "date",
    "amount",
    "code",
    "phone",
    "email",
    "address",
    "numeric",
    "free_text",
    "other",
}

TYPE_TO_BASE = {
    "person_name": "person_name_extra",
    "organization": "organization_extra",
    "location": "location_extra",
    "product": "product_extra",
    "brand": "brand_extra",
    "date": "date_extra",
    "amount": "amount_extra",
    "code": "code_extra",
    "phone": "phone_extra",
    "email": "email_extra",
    "address": "address_extra",
    "numeric": "numeric_extra",
    "free_text": "free_text_extra",
    "other": "entity_extra",
}


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _sanitize_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", value.strip().casefold())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned


def _normalize_type(value: Any) -> str:
    cleaned = _sanitize_name(str(value))
    if cleaned in ALLOWED_TYPES:
        return cleaned
    return "other"


def _outside_placeholder_chunks(text: str, chunk_chars: int) -> List[Tuple[int, str]]:
    lines = text.splitlines(keepends=True)
    chunks: List[Tuple[int, str]] = []
    current_lines: List[str] = []
    current_len = 0
    line_start = 0
    char_cursor = 0

    for line in lines:
        if not current_lines:
            line_start = char_cursor
        if current_lines and current_len + len(line) > chunk_chars:
            chunks.append((line_start, "".join(current_lines)))
            current_lines = [line]
            current_len = len(line)
            line_start = char_cursor
        else:
            current_lines.append(line)
            current_len += len(line)
        char_cursor += len(line)

    if current_lines:
        chunks.append((line_start, "".join(current_lines)))

    return chunks or [(0, text)]


def _slice_template_window(
    template_text: str,
    *,
    chunk_start: int,
    chunk_len: int,
    margin: int,
) -> Tuple[int, int, str]:
    if not template_text:
        return (0, 0, "")
    start = max(0, chunk_start - margin)
    end = min(len(template_text), chunk_start + chunk_len + margin)
    return (start, end, template_text[start:end])


def _looks_like_boilerplate(candidate_text: str) -> bool:
    stripped = candidate_text.strip()
    if len(stripped) < 3:
        return True
    if len(stripped) > 140:
        return True
    if stripped.count(" ") > 14:
        return True
    if PLACEHOLDER_PATTERN.search(stripped):
        return True
    return False


def _fallback_name_for_type(value_type: str) -> str:
    return TYPE_TO_BASE.get(value_type, TYPE_TO_BASE["other"])


def infer_missing_gt_keys(
    raw_text: str,
    template_text: str,
    gt: Dict[str, Any],
    missing_keys: Sequence[str],
    *,
    no_llm: bool,
    client: Optional[LightningChatClient],
    prompt_path,
    chunk_chars: int,
) -> Tuple[List[MissingKeyInference], Dict[str, Any]]:
    if not missing_keys:
        return [], {"provider": "local_llm_missing_gt", "reason": "no_missing_keys"}

    fallback = [
        MissingKeyInference(
            key=key,
            proposed_text=None,
            confidence=0.0,
            provider="local_llm_missing_gt",
            reason="no_inference",
        )
        for key in missing_keys
    ]
    if no_llm or client is None:
        return fallback, {
            "provider": "local_llm_missing_gt",
            "enabled": False,
            "reason": "disabled_or_no_client",
            "chunk_reports": [],
        }

    prompt_template = load_prompt(prompt_path, DEFAULT_MISSING_GT_PROMPT)
    chunk_reports: List[Dict[str, Any]] = []
    by_key: Dict[str, MissingKeyInference] = {}

    margin = max(120, chunk_chars // 5)
    for chunk_index, (chunk_start, chunk_text) in enumerate(
        _outside_placeholder_chunks(raw_text, chunk_chars), start=1
    ):
        template_window_start, template_window_end, template_chunk = _slice_template_window(
            template_text,
            chunk_start=chunk_start,
            chunk_len=len(chunk_text),
            margin=margin,
        )
        missing_key_lines = ",\n".join(
            [
                f'  "{key}": "{json_value_to_text(gt.get(key)).replace(chr(34), chr(39))}"'
                for key in missing_keys
            ]
        )
        prompt = (
            prompt_template
            + "\n\nMissing target keys:\n"
            + "{\n"
            + missing_key_lines
            + "\n}\n\nCurrent template chunk:\n"
            + template_chunk
            + "\n\nRaw OCR chunk:\n"
            + chunk_text
            + "\n\nReturn strict JSON only."
        )
        try:
            response_text, meta = client.local_chat(prompt)
        except Exception as exc:  # pragma: no cover
            chunk_reports.append(
                {
                    "chunk_index": chunk_index,
                    "status": "error",
                    "error": str(exc),
                    "template_window_start": template_window_start,
                    "template_window_end": template_window_end,
                }
            )
            continue

        parsed = parse_json_loose(response_text, fallback={})
        if not isinstance(parsed, dict):
            chunk_reports.append(
                {
                    "chunk_index": chunk_index,
                    "status": "invalid_json",
                    "meta": meta.to_record(),
                    "template_window_start": template_window_start,
                    "template_window_end": template_window_end,
                }
            )
            continue

        accepted_count = 0
        for key in missing_keys:
            item = parsed.get(key)
            if not isinstance(item, dict):
                continue
            proposed_text = item.get("proposed_text")
            proposed = str(proposed_text).strip() if proposed_text is not None else None
            if proposed in {"", "null", "None"}:
                proposed = None
            candidate = MissingKeyInference(
                key=key,
                proposed_text=proposed,
                confidence=_safe_float(item.get("confidence", 0.0)),
                provider="local_llm_missing_gt",
                reason=str(item.get("reason", "chunk_match")).strip(),
            )
            existing = by_key.get(key)
            if existing is None or candidate.confidence > existing.confidence:
                by_key[key] = candidate
            if candidate.proposed_text:
                accepted_count += 1

        chunk_reports.append(
            {
                "chunk_index": chunk_index,
                "status": "ok",
                "accepted": accepted_count,
                "meta": meta.to_record(),
                "template_window_start": template_window_start,
                "template_window_end": template_window_end,
            }
        )

    final: List[MissingKeyInference] = []
    for item in fallback:
        final.append(by_key.get(item.key, item))

    return final, {
        "provider": "local_llm_missing_gt",
        "enabled": True,
        "count": len([item for item in final if item.proposed_text]),
        "chunk_reports": chunk_reports,
    }


def apply_missing_gt_inferences(
    text: str,
    inferences: Sequence[MissingKeyInference],
) -> Tuple[str, List[ReplacementRecord], List[str]]:
    out = text
    records: List[ReplacementRecord] = []
    still_unmatched: List[str] = []

    for inference in inferences:
        if not inference.proposed_text:
            still_unmatched.append(inference.key)
            continue

        token = placeholder_for(inference.key)
        matched_text = inference.proposed_text
        if parse_date(inference.proposed_text) is not None:
            literals = [inference.proposed_text]
            literals.extend(
                variant
                for variant in date_variants(inference.proposed_text)
                if variant != inference.proposed_text
            )
            updated, span, matched_literal = replace_first_matching_literal_outside_placeholders(
                out,
                literals,
                token,
                ignore_case=True,
                boundary_checker=date_boundary_ok,
            )
            if matched_literal is not None:
                matched_text = matched_literal
        else:
            updated, span = replace_first_literal_outside_placeholders(
                out,
                inference.proposed_text,
                token,
                ignore_case=True,
            )
            matched_literal = inference.proposed_text if span is not None else None
        if span is None:
            still_unmatched.append(inference.key)
            continue

        out = updated
        records.append(
            ReplacementRecord(
                key=inference.key,
                placeholder=token,
                canonical_value=inference.proposed_text,
                matched_text=matched_text,
                strategy=(
                    "semantic_missing_gt_date_variant"
                    if matched_text != inference.proposed_text
                    else "semantic_missing_gt"
                ),
                confidence=inference.confidence,
                positions=[span],
                source_step="step03_local_llm",
            )
        )

    return out, records, still_unmatched


def infer_extra_placeholders(
    template_text: str,
    *,
    no_llm: bool,
    client: Optional[LightningChatClient],
    prompt_path,
    gt_keys: Sequence[str],
    chunk_chars: int,
) -> Tuple[List[ExtraPlaceholderInference], Dict[str, Any]]:
    if no_llm or client is None:
        return [], {
            "provider": "local_llm_extra_placeholders",
            "enabled": False,
            "reason": "disabled_or_no_client",
            "chunk_reports": [],
        }

    prompt_template = load_prompt(prompt_path, DEFAULT_LOCAL_EXTRA_PROMPT)
    gt_keys_set = {key.casefold() for key in gt_keys}
    chunk_reports: List[Dict[str, Any]] = []
    raw_candidates: List[Tuple[int, ExtraPlaceholderInference]] = []

    for chunk_index, (_, chunk_text) in enumerate(
        _outside_placeholder_chunks(template_text, chunk_chars), start=1
    ):
        prompt = (
            prompt_template
            + "\n\nImmutable GT placeholders:\n"
            + ", ".join(sorted(gt_keys))
            + "\n\nTemplate chunk:\n"
            + chunk_text
            + "\n\nReturn strict JSON array only."
        )
        try:
            response_text, meta = client.local_chat(prompt)
        except Exception as exc:  # pragma: no cover
            chunk_reports.append(
                {
                    "chunk_index": chunk_index,
                    "status": "error",
                    "error": str(exc),
                }
            )
            continue

        parsed = parse_json_loose(response_text, fallback=[])
        if not isinstance(parsed, list):
            chunk_reports.append(
                {
                    "chunk_index": chunk_index,
                    "status": "invalid_json",
                    "meta": meta.to_record(),
                }
            )
            continue

        accepted = 0
        for item in parsed:
            if not isinstance(item, dict):
                continue
            text_value = str(item.get("text", "")).strip()
            if _looks_like_boilerplate(text_value):
                continue
            proposed_name = _sanitize_name(str(item.get("name", "")))
            if proposed_name in gt_keys_set:
                proposed_name = ""
            inference = ExtraPlaceholderInference(
                text=text_value,
                name=proposed_name,
                value_type=_normalize_type(item.get("type", "other")),
                confidence=_safe_float(item.get("confidence", 0.0), default=0.55),
                description=str(
                    item.get("description", "semantic extra placeholder")
                ).strip(),
                rules=[
                    str(rule).strip()
                    for rule in item.get("rules", [])
                    if isinstance(rule, str) and str(rule).strip()
                ],
                reason=str(item.get("reason", "chunk_extra")).strip(),
                provider="local_llm",
                source_step="step03_local_llm",
            )
            raw_candidates.append((len(raw_candidates), inference))
            accepted += 1

        chunk_reports.append(
            {
                "chunk_index": chunk_index,
                "status": "ok",
                "accepted": accepted,
                "meta": meta.to_record(),
            }
        )

    deduped: Dict[Tuple[str, str], Tuple[int, ExtraPlaceholderInference]] = {}
    for ordinal, item in raw_candidates:
        key = (item.text.casefold(), item.name.casefold())
        existing = deduped.get(key)
        if existing is None or item.confidence > existing[1].confidence:
            deduped[key] = (ordinal, item)

    ordered = sorted(deduped.values(), key=lambda entry: entry[0])
    counts: Dict[str, int] = defaultdict(int)
    seen_name_for_text: Dict[Tuple[str, str], str] = {}
    materialized: List[ExtraPlaceholderInference] = []

    for _, item in ordered:
        base = item.name or _fallback_name_for_type(item.value_type)
        base = _sanitize_name(base) or _fallback_name_for_type(item.value_type)
        if base in gt_keys_set:
            base = _fallback_name_for_type(item.value_type)

        text_key = (base, item.text.casefold())
        final_name = seen_name_for_text.get(text_key)
        if final_name is None:
            counts[base] += 1
            final_name = base if counts[base] == 1 else f"{base}_{counts[base]}"
            seen_name_for_text[text_key] = final_name

        materialized.append(
            ExtraPlaceholderInference(
                text=item.text,
                name=final_name,
                value_type=item.value_type,
                confidence=item.confidence,
                description=item.description,
                rules=list(item.rules),
                reason=item.reason,
                provider=item.provider,
                source_step=item.source_step,
            )
        )

    return materialized, {
        "provider": "local_llm_extra_placeholders",
        "enabled": True,
        "count": len(materialized),
        "chunk_reports": chunk_reports,
    }


def apply_extra_placeholders(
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
        spans = collect_literal_spans(out, inference.text, [])
        if not spans:
            continue
        out = apply_spans(out, spans, token)
        records.append(
            ReplacementRecord(
                key=inference.name,
                placeholder=token,
                canonical_value=inference.text,
                matched_text=inference.text,
                strategy="semantic_extra",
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
                "reason": inference.reason,
            }
        )

    return out, records, details
