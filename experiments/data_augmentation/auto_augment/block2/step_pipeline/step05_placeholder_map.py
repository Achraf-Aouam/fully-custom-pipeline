from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

from auto_augment.block2.step_pipeline.contracts import (
    Block1Record,
    PlaceholderDetail,
    ReplacementRecord,
)
from auto_augment.block2.step_pipeline.step02_obfuscation import json_value_to_text


TYPE_HINTS = {
    "date": "date",
    "amount": "monetary_amount",
    "total": "monetary_amount",
    "tax": "monetary_amount",
    "person": "person_name",
    "name": "person_name",
    "organization": "organization",
    "company": "organization",
    "client": "organization",
    "supplier": "organization",
    "location": "location",
    "city": "location",
    "address": "address",
    "phone": "phone",
    "email": "email",
    "code": "alphanumeric_code",
    "ref": "alphanumeric_code",
    "id": "alphanumeric_code",
    "vin": "alphanumeric_code",
    "chassis": "alphanumeric_code",
    "brand": "brand",
    "product": "product",
}


def _infer_type_from_name(name: str) -> str:
    lower = name.casefold()
    for hint, output in TYPE_HINTS.items():
        if hint in lower:
            return output
    return "other"


def _find_hint_for_name(
    name: str,
    extra_detail_hints: Sequence[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    for item in extra_detail_hints:
        if str(item.get("name", "")).strip().casefold() == name.casefold():
            return item
    return None


def _record_to_detail(
    record: ReplacementRecord,
    *,
    source: str,
    value_type: str,
    description: str,
    nullable: bool,
    rules: Optional[Sequence[str]] = None,
    provenance: Optional[Dict[str, Any]] = None,
) -> PlaceholderDetail:
    return PlaceholderDetail(
        name=record.key,
        source=source,
        value_type=value_type,
        description=description,
        consistent=record.occurrences > 1,
        confidence=record.confidence,
        occurrences=record.occurrences,
        spans=list(record.positions),
        canonical_value=record.canonical_value,
        surface_examples=[record.matched_text],
        nullable=nullable,
        rules=list(rules or []),
        provenance=provenance or {},
    )


def _variability_class(occurrences: int, consistent: bool) -> str:
    if consistent and occurrences > 1:
        return "document_consistent"
    if consistent:
        return "single_occurrence_consistent"
    if occurrences > 1:
        return "multi_occurrence_variable"
    return "single_occurrence_variable"


def build_placeholder_map(
    sample: Block1Record,
    *,
    gt_records: Sequence[ReplacementRecord],
    extra_records: Sequence[ReplacementRecord],
    extra_detail_hints: Sequence[Dict[str, Any]],
    missing_gt_keys: Sequence[str],
    renames_applied: Mapping[str, str],
    global_rules: Sequence[str],
) -> Dict[str, Any]:
    gt_record_map: Dict[str, ReplacementRecord] = {
        record.key: record for record in gt_records
    }
    extra_record_map: Dict[str, ReplacementRecord] = {
        record.key: record for record in extra_records
    }

    gt_details: Dict[str, Dict[str, Any]] = {}
    missing_target_keys: Dict[str, Dict[str, Any]] = {}

    for key, raw_value in sample.gt.items():
        canonical = json_value_to_text(raw_value)
        record = gt_record_map.get(key)
        if record is None:
            missing_target_keys[key] = {
                "type": _infer_type_from_name(key),
                "nullable": True,
                "present_in_template": False,
                "emit_when_missing": None,
                "canonical_value": canonical or None,
            }
            continue

        detail = _record_to_detail(
            record,
            source="gt",
            value_type=_infer_type_from_name(key),
            description=f"GT extraction target for key {key}",
            nullable=True,
            provenance={
                "strategy": record.strategy,
                "source_step": record.source_step,
            },
        )
        detail_record = detail.to_record()
        detail_record["generation_policy"] = "gt_target"
        detail_record["variability_class"] = _variability_class(
            detail.occurrences,
            detail.consistent,
        )
        detail_record["utility_score"] = 1.0
        detail_record["keep_static"] = False
        detail_record["risk_flags"] = []
        gt_details[key] = detail_record

    for key in missing_gt_keys:
        if key not in missing_target_keys:
            missing_target_keys[key] = {
                "type": _infer_type_from_name(key),
                "nullable": True,
                "present_in_template": False,
                "emit_when_missing": None,
                "canonical_value": json_value_to_text(sample.gt.get(key)) or None,
            }

    non_gt_details: Dict[str, Dict[str, Any]] = {}
    for name, record in sorted(extra_record_map.items()):
        hint = _find_hint_for_name(name, extra_detail_hints)
        value_type = str(hint.get("type", "")).strip() if hint else ""
        if not value_type:
            value_type = _infer_type_from_name(name)

        description = (
            str(hint.get("description", "")).strip()
            if hint
            else f"Semantic extra placeholder inferred by Block 2 ({name})"
        )
        rules = [
            str(item).strip()
            for item in (hint.get("rules", []) if hint else [])
            if str(item).strip()
        ]
        detail = _record_to_detail(
            record,
            source=str(hint.get("source", "semantic")).strip() if hint else "semantic",
            value_type=value_type,
            description=description,
            nullable=False,
            rules=rules,
            provenance={
                "strategy": record.strategy,
                "source_step": record.source_step,
                "confidence_hint": (
                    float(hint.get("confidence", record.confidence))
                    if hint
                    else record.confidence
                ),
            },
        )
        detail_record = detail.to_record()
        keep_static = bool(hint.get("keep_static", False)) if hint else False
        generation_policy = (
            str(hint.get("generation_policy", "")).strip() if hint else ""
        ) or ("keep_static" if keep_static else "generate")
        utility_score = (
            float(hint.get("utility_score", record.confidence))
            if hint
            else float(record.confidence)
        )
        risk_flags = (
            [str(item).strip() for item in hint.get("risk_flags", []) if str(item).strip()]
            if hint
            else []
        )
        detail_record["generation_policy"] = generation_policy
        detail_record["variability_class"] = (
            str(hint.get("variability_class", "")).strip()
            if hint and str(hint.get("variability_class", "")).strip()
            else _variability_class(detail.occurrences, detail.consistent)
        )
        detail_record["utility_score"] = round(max(0.0, min(1.0, utility_score)), 2)
        detail_record["keep_static"] = keep_static
        detail_record["risk_flags"] = risk_flags
        non_gt_details[name] = detail_record

    return {
        "doc_id": sample.doc_id,
        "corpus": sample.corpus_name,
        "template": "template_v4.md",
        "gt_keys": gt_details,
        "missing_target_keys": missing_target_keys,
        "non_gt_keys": non_gt_details,
        "rules": sorted({rule for rule in global_rules if str(rule).strip()}),
        "renames_applied": dict(renames_applied),
    }
