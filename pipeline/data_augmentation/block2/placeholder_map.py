from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pipeline.data_augmentation.block2.contracts import (
    ReplacementRecord,
    SemanticReviewOutput,
)


TYPE_HINTS = {
    "date": "date",
    "phone": "phone",
    "gsm": "phone",
    "mobile": "phone",
    "fax": "phone",
    "email": "email",
    "website": "other",
    "url": "other",
    "amount": "monetary_amount",
    "total": "monetary_amount",
    "price": "monetary_amount",
    "tax": "monetary_amount",
    "weight": "numeric",
    "poids": "numeric",
    "quantity": "numeric",
    "quantite": "numeric",
    "number": "numeric",
    "name": "person_name",
    "sender": "organization",
    "client": "organization",
    "company": "organization",
    "city": "location",
    "ville": "location",
    "address": "address",
    "adresse": "address",
    "code": "alphanumeric_code",
    "ref": "alphanumeric_code",
    "reference": "alphanumeric_code",
    "vin": "alphanumeric_code",
    "ice": "alphanumeric_code",
    "cnss": "alphanumeric_code",
    "patente": "alphanumeric_code",
}

PLACEHOLDER_RE = re.compile(r"\{\{([A-Za-z0-9_]+)\}\}")
SANITIZE_NAME_RE = re.compile(r"[^A-Za-z0-9_]")


def extract_placeholder_names(template_text: str) -> List[str]:
    seen = set()
    names: List[str] = []
    for match in PLACEHOLDER_RE.finditer(template_text):
        name = match.group(1)
        if name in seen:
            continue
        seen.add(name)
        names.append(name)
    return names


def _sanitize_placeholder_name(name: str) -> str:
    return SANITIZE_NAME_RE.sub("_", str(name).strip())


def _infer_type(name: str) -> str:
    name_lower = name.lower()
    for hint, vtype in TYPE_HINTS.items():
        if hint in name_lower:
            return vtype
    return "other"


_FORMAT_FAMILY_MAP: Dict[str, str] = {
    "date": "date",
    "monetary_amount": "monetary",
    "numeric": "numeric",
    "phone": "phone",
    "email": "text",
    "address": "text",
    "person_name": "text",
    "organization": "text",
    "location": "text",
    "alphanumeric_code": "text",
    "other": "text",
}


def _infer_format_family(inferred_type: str) -> str:
    return _FORMAT_FAMILY_MAP.get(inferred_type, "text")


def synthesize_placeholder_detail(
    name: str,
    *,
    source: str,
    confidence: float = 0.35,
    description: Optional[str] = None,
    provenance: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    sanitized = _sanitize_placeholder_name(name)
    inferred_type = _infer_type(sanitized)
    return {
        "name": sanitized,
        "source": source,
        "type": inferred_type,
        "format_family": _infer_format_family(inferred_type),
        "description": description
        or f"Synthesized placeholder inferred from final template: {sanitized}",
        "consistent": False,
        "confidence": confidence,
        "occurrences": 1,
        "canonical_value": None,
        "surface_examples": [],
        "nullable": False,
        "rules": [],
        "provenance": provenance or {"strategy": "template_sync"},
        "generation_policy": "generate",
        "variability_class": "single_occurrence_variable",
        "utility_score": round(confidence, 2),
        "keep_static": False,
        "risk_flags": [],
    }


def _merge_detail(existing: Dict[str, Any], incoming: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(existing)
    for key, value in incoming.items():
        if key == "name":
            merged[key] = value
            continue
        if key == "rules":
            merged[key] = list(dict.fromkeys(list(merged.get(key, [])) + list(value or [])))
            continue
        if key == "surface_examples":
            merged[key] = list(
                dict.fromkeys(list(merged.get(key, [])) + list(value or []))
            )
            continue
        if key == "provenance":
            merged[key] = {**dict(merged.get(key, {})), **dict(value or {})}
            continue
        if merged.get(key) in (None, "", [], {}) and value not in (None, "", [], {}):
            merged[key] = value
        elif key == "confidence":
            merged[key] = max(float(merged.get(key, 0.0)), float(value or 0.0))
        elif key == "occurrences":
            merged[key] = max(int(merged.get(key, 0)), int(value or 0))
    return merged


def _record_to_detail(record: ReplacementRecord) -> Dict[str, Any]:
    return {
        "name": record.key,
        "source": record.source_step,
        "type": _infer_type(record.key),
        "description": f"Extra placeholder: {record.key}",
        "consistent": record.occurrences > 1,
        "confidence": record.confidence,
        "occurrences": record.occurrences,
        "canonical_value": record.canonical_value,
        "surface_examples": [record.matched_text] if record.matched_text else [],
        "nullable": False,
        "rules": [],
        "provenance": {"strategy": record.strategy},
        "generation_policy": "generate",
        "variability_class": (
            "document_consistent"
            if record.occurrences > 1
            else "single_occurrence_variable"
        ),
        "utility_score": round(record.confidence, 2),
        "keep_static": False,
        "risk_flags": [],
    }


def _apply_review_renames(
    details: Dict[str, Dict[str, Any]],
    review: Optional[SemanticReviewOutput],
    *,
    gt_key_set: set[str],
) -> Dict[str, Dict[str, Any]]:
    updated = dict(details)
    if not review:
        return updated

    for old_name, requested_new_name in review.renames.items():
        if old_name in gt_key_set:
            continue
        new_name = _sanitize_placeholder_name(requested_new_name)
        if not new_name or new_name in gt_key_set:
            continue
        detail = updated.pop(old_name, None)
        if detail is None:
            continue
        renamed = dict(detail)
        renamed["name"] = new_name
        renamed["source"] = "semantic_review"
        renamed["provenance"] = {
            **dict(renamed.get("provenance", {})),
            "renamed_from": old_name,
            "review_origin": "semantic_review",
        }
        if new_name in updated:
            updated[new_name] = _merge_detail(updated[new_name], renamed)
        else:
            updated[new_name] = renamed

    return updated


def _review_extra_details(
    review: Optional[SemanticReviewOutput],
    *,
    gt_key_set: set[str],
) -> Dict[str, Dict[str, Any]]:
    extras: Dict[str, Dict[str, Any]] = {}
    if not review:
        return extras

    for raw in review.extra_placeholders:
        if not isinstance(raw, dict):
            continue
        raw_name = raw.get("name") or raw.get("placeholder") or raw.get("key")
        name = _sanitize_placeholder_name(raw_name)
        if not name or name in gt_key_set:
            continue
        detail = synthesize_placeholder_detail(
            name,
            source="semantic_review_extra",
            confidence=float(raw.get("confidence", 0.4) or 0.4),
            description=raw.get("description")
            or f"Extra placeholder proposed by semantic review: {name}",
            provenance={"strategy": "semantic_review_extra"},
        )
        if raw.get("type"):
            detail["type"] = str(raw["type"])
        if raw.get("rules"):
            detail["rules"] = list(raw["rules"])
        extras[name] = _merge_detail(extras.get(name, detail), detail)
    return extras


def _build_gt_details(
    gt: Dict[str, Any],
    gt_records: Sequence[ReplacementRecord],
) -> Dict[str, Dict[str, Any]]:
    gt_details: Dict[str, Dict[str, Any]] = {}
    for record in gt_records:
        gt_details[record.key] = {
            "name": record.key,
            "source": "gt",
            "type": _infer_type(record.key),
            "description": f"GT field: {record.key}",
            "consistent": record.occurrences > 1,
            "confidence": record.confidence,
            "occurrences": record.occurrences,
            "canonical_value": record.canonical_value,
            "surface_examples": [record.matched_text] if record.matched_text else [],
            "nullable": False,
            "rules": [],
            "provenance": {"strategy": record.strategy},
        }

    for key, value in gt.items():
        if key in gt_details:
            continue
        gt_details[key] = {
            "name": key,
            "source": "gt",
            "type": _infer_type(key),
            "description": f"GT field: {key}",
            "consistent": False,
            "confidence": 0.5,
            "occurrences": 1,
            "canonical_value": value,
            "surface_examples": [],
            "nullable": False,
            "rules": [],
            "provenance": {"strategy": "gt_fallback"},
        }
    return gt_details


def build_placeholder_map(
    template_text: str,
    *,
    gt: Dict[str, Any],
    gt_records: Sequence[ReplacementRecord],
    extra_records: Sequence[ReplacementRecord],
    extra_details: Sequence[Dict[str, Any]],
    review: Optional[SemanticReviewOutput] = None,
    unmatched_keys: Sequence[str] = (),
    sync_with_final_template: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    gt_key_set = set(gt.keys())
    final_placeholder_names = extract_placeholder_names(template_text)

    gt_details = _build_gt_details(gt, gt_records)

    non_gt_details: Dict[str, Dict[str, Any]] = {}
    for detail in extra_details:
        name = _sanitize_placeholder_name(detail.get("name", ""))
        if not name or name in gt_key_set:
            continue
        shaped = {
            **synthesize_placeholder_detail(
                name,
                source=str(detail.get("source", "step03_structured")),
                confidence=float(detail.get("confidence", 0.5) or 0.5),
                description=detail.get("description"),
                provenance={"strategy": "extra_details"},
            ),
            **detail,
            "name": name,
        }
        non_gt_details[name] = _merge_detail(non_gt_details.get(name, shaped), shaped)

    for record in extra_records:
        if record.key in gt_key_set:
            continue
        shaped = _record_to_detail(record)
        non_gt_details[record.key] = _merge_detail(
            non_gt_details.get(record.key, shaped), shaped
        )

    non_gt_details = _apply_review_renames(
        non_gt_details, review, gt_key_set=gt_key_set
    )
    review_extras = _review_extra_details(review, gt_key_set=gt_key_set)
    for name, detail in review_extras.items():
        non_gt_details[name] = _merge_detail(non_gt_details.get(name, detail), detail)

    raw_detail_names = set(gt_details) | set(non_gt_details)
    final_name_set = set(final_placeholder_names)
    missing_in_map = sorted(final_name_set - raw_detail_names)
    missing_in_template = sorted(raw_detail_names - final_name_set)

    final_gt_details: Dict[str, Dict[str, Any]] = {}
    final_non_gt_details: Dict[str, Dict[str, Any]] = {}
    synthesized_placeholder_names: List[str] = []

    if sync_with_final_template:
        for name in final_placeholder_names:
            if name in gt_key_set:
                detail = gt_details.get(name) or synthesize_placeholder_detail(
                    name,
                    source="template_sync_gt",
                    confidence=0.4,
                    description=f"Synthesized GT placeholder inferred from final template: {name}",
                    provenance={"strategy": "template_sync_gt"},
                )
                final_gt_details[name] = detail
                continue

            detail = non_gt_details.get(name)
            if detail is None:
                detail = synthesize_placeholder_detail(
                    name,
                    source="template_sync",
                    confidence=0.35,
                    provenance={"strategy": "template_sync"},
                )
                synthesized_placeholder_names.append(name)
            final_non_gt_details[name] = detail
    else:
        final_gt_details = {
            name: detail for name, detail in gt_details.items() if name in final_name_set
        }
        final_non_gt_details = {
            name: detail
            for name, detail in non_gt_details.items()
            if name in final_name_set
        }

    missing_target_keys: Dict[str, None] = {}
    for key in unmatched_keys:
        if key in gt_key_set and key not in final_gt_details:
            missing_target_keys[key] = None

    global_rules: List[str] = []
    if review:
        global_rules = list(review.global_rules)

    pmap = {
        "gt_placeholders": final_gt_details,
        "non_gt_placeholders": final_non_gt_details,
        "missing_target_keys": missing_target_keys,
        "global_rules": global_rules,
    }
    parity = {
        "template_placeholder_count": len(final_placeholder_names),
        "mapped_placeholder_count": len(final_gt_details) + len(final_non_gt_details),
        "missing_in_map": missing_in_map,
        "missing_in_template": missing_in_template,
        "synthesized_placeholder_names": synthesized_placeholder_names,
        "template_placeholder_names": final_placeholder_names,
    }
    return pmap, parity
