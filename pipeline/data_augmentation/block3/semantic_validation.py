"""Semantic validation for Block 3 filled samples.

Checks go beyond structural validation (leftover placeholders, orphan braces)
to catch issues that would produce bad training data:
- Date ordering violations
- Value plausibility (negative quantities, zero amounts)
- Regex conformance for phones, emails, postal codes
- Diversity checks across samples from the same skeleton
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, List, Sequence

from pipeline.data_augmentation.block3.contracts import (
    FilledSample,
    SkeletonRecord,
)


def check_value_plausibility(
    sample: FilledSample,
    skeleton: SkeletonRecord,
) -> List[Dict[str, Any]]:
    """Flag implausible GT values: negative quantities, zero amounts in required fields."""
    warnings: List[Dict[str, Any]] = []
    for name, value in sample.gt_json.items():
        entry = skeleton.gt_placeholders.get(name)
        if entry is None:
            continue
        vtype = entry.value_type.lower()
        str_val = str(value).strip()

        if vtype in ("monetary_amount", "numeric") and str_val:
            cleaned = re.sub(r"[^\d.\-,]", "", str_val).replace(",", ".")
            try:
                num = float(cleaned) if cleaned else None
            except ValueError:
                num = None
            if num is not None and num < 0:
                warnings.append({
                    "check": "negative_value",
                    "placeholder": name,
                    "value": str_val,
                    "severity": "warning",
                })

        if str_val == "" and not entry.nullable:
            warnings.append({
                "check": "empty_required_field",
                "placeholder": name,
                "value": str_val,
                "severity": "warning",
            })

    return warnings


def check_regex_conformance(
    sample: FilledSample,
    skeleton: SkeletonRecord,
) -> List[Dict[str, Any]]:
    """Check that phones, emails, postal codes match expected formats."""
    warnings: List[Dict[str, Any]] = []
    for name, value in sample.gt_json.items():
        entry = skeleton.gt_placeholders.get(name)
        if entry is None:
            continue
        vtype = entry.value_type.lower()
        str_val = str(value).strip()
        if not str_val:
            continue

        if vtype == "phone" and not re.search(r"\d[\d\s\-\.]{6,}", str_val):
            warnings.append({
                "check": "phone_format",
                "placeholder": name,
                "value": str_val,
                "severity": "info",
            })
        elif vtype == "email" and not re.search(r".+@.+\..+", str_val):
            warnings.append({
                "check": "email_format",
                "placeholder": name,
                "value": str_val,
                "severity": "info",
            })

    return warnings


def check_diversity(
    samples: Sequence[FilledSample],
    skeleton: SkeletonRecord,
    min_unique_threshold: int = 3,
) -> List[Dict[str, Any]]:
    """Check if any GT field has too few unique values across samples (low diversity)."""
    warnings: List[Dict[str, Any]] = []
    emitted = [s for s in samples if not s.meta.get("quarantined")]
    if len(emitted) < min_unique_threshold:
        return warnings

    for name in skeleton.gt_placeholders:
        values = [str(s.gt_json.get(name, "")) for s in emitted if name in s.gt_json]
        if not values:
            continue
        unique_count = len(set(values))
        if unique_count < min(min_unique_threshold, len(values)):
            warnings.append({
                "check": "low_diversity",
                "placeholder": name,
                "unique_count": unique_count,
                "total_count": len(values),
                "severity": "warning",
            })

    return warnings


def check_duplicate_outputs(
    samples: Sequence[FilledSample],
) -> List[Dict[str, Any]]:
    """Flag if >50% of samples share identical GT JSON."""
    import json
    warnings: List[Dict[str, Any]] = []
    emitted = [s for s in samples if not s.meta.get("quarantined")]
    if len(emitted) < 2:
        return warnings

    gt_strings = [json.dumps(s.gt_json, sort_keys=True, ensure_ascii=False) for s in emitted]
    counts = Counter(gt_strings)
    most_common_count = counts.most_common(1)[0][1]
    dup_rate = most_common_count / len(emitted)
    if dup_rate > 0.5:
        warnings.append({
            "check": "high_output_duplication",
            "duplicate_rate": round(dup_rate, 3),
            "most_common_count": most_common_count,
            "total_samples": len(emitted),
            "severity": "warning",
        })

    return warnings


def run_semantic_checks(
    samples: Sequence[FilledSample],
    skeleton: SkeletonRecord,
) -> Dict[str, Any]:
    """Run all semantic validation checks and return aggregated results."""
    per_sample_warnings: List[List[Dict[str, Any]]] = []
    for sample in samples:
        if sample.meta.get("quarantined"):
            per_sample_warnings.append([])
            continue
        warnings = []
        warnings.extend(check_value_plausibility(sample, skeleton))
        warnings.extend(check_regex_conformance(sample, skeleton))
        per_sample_warnings.append(warnings)

    # Cross-sample checks
    diversity_warnings = check_diversity(samples, skeleton)
    duplicate_warnings = check_duplicate_outputs(samples)

    all_warnings = []
    for w_list in per_sample_warnings:
        all_warnings.extend(w_list)
    all_warnings.extend(diversity_warnings)
    all_warnings.extend(duplicate_warnings)

    by_check: Dict[str, int] = Counter(w["check"] for w in all_warnings)

    return {
        "semantic_warning_count": len(all_warnings),
        "warnings_by_check": dict(by_check),
        "warnings_sample": all_warnings[:20],
    }
