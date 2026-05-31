from __future__ import annotations

from typing import Any, Dict, List, Sequence

from auto_augment.block3.step_pipeline.contracts import FilledSample, GenerationTier


def compute_factory_coverage(
    result: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute coverage metrics for a single skeleton's factories."""
    tier_assignments = result.get("tier_assignments", {})
    factories = result.get("factories", {})

    total_placeholders = len(tier_assignments)
    covered = sum(1 for name in tier_assignments if name in factories)
    tier_dist = {}
    for tier_val in tier_assignments.values():
        tier_dist[tier_val] = tier_dist.get(tier_val, 0) + 1

    values_per_factory = {}
    for name, fdata in factories.items():
        values_per_factory[name] = fdata.get("values_count", 0)

    avg_values = (
        round(sum(values_per_factory.values()) / len(values_per_factory), 1)
        if values_per_factory
        else 0
    )

    return {
        "total_placeholders": total_placeholders,
        "factories_built": covered,
        "coverage_pct": round(covered / total_placeholders * 100, 1) if total_placeholders else 0,
        "tier_distribution": tier_dist,
        "avg_values_per_factory": avg_values,
        "fallback_count": sum(
            1 for f in factories.values() if f.get("fallback_used", False)
        ),
    }


def compute_sample_metrics(
    samples: Sequence[FilledSample],
) -> Dict[str, Any]:
    """Compute quality metrics across generated samples."""
    if not samples:
        return {"count": 0}

    gt_key_counts: Dict[str, int] = {}
    non_null_gt_counts: Dict[str, int] = {}
    unique_values: Dict[str, set] = {}

    for sample in samples:
        for key, val in sample.gt_json.items():
            gt_key_counts[key] = gt_key_counts.get(key, 0) + 1
            if val is not None:
                non_null_gt_counts[key] = non_null_gt_counts.get(key, 0) + 1
                unique_values.setdefault(key, set()).add(str(val))

    value_diversity = {
        key: len(vals)
        for key, vals in unique_values.items()
    }

    return {
        "count": len(samples),
        "gt_keys_in_all_samples": list(gt_key_counts.keys()),
        "gt_key_coverage_pct": {
            key: round(count / len(samples) * 100, 1)
            for key, count in gt_key_counts.items()
        },
        "non_null_rate_pct": {
            key: round(count / len(samples) * 100, 1)
            for key, count in non_null_gt_counts.items()
        },
        "value_diversity": value_diversity,
        "avg_diversity": (
            round(sum(value_diversity.values()) / len(value_diversity), 1)
            if value_diversity
            else 0
        ),
    }


def compute_run_summary(
    all_results: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute aggregate metrics across all processed skeletons."""
    total_skeletons = len(all_results)
    total_samples = sum(r.get("samples_count", 0) for r in all_results)
    total_factories = sum(r.get("factories_count", 0) for r in all_results)

    tier_totals: Dict[str, int] = {}
    for result in all_results:
        for tier_val in result.get("tier_assignments", {}).values():
            tier_totals[tier_val] = tier_totals.get(tier_val, 0) + 1

    fallback_count = 0
    for result in all_results:
        for fdata in result.get("factories", {}).values():
            if fdata.get("fallback_used", False):
                fallback_count += 1

    return {
        "total_skeletons": total_skeletons,
        "total_samples": total_samples,
        "total_factories": total_factories,
        "tier_distribution": tier_totals,
        "fallback_count": fallback_count,
        "avg_factories_per_skeleton": (
            round(total_factories / total_skeletons, 1) if total_skeletons else 0
        ),
        "avg_samples_per_skeleton": (
            round(total_samples / total_skeletons, 1) if total_skeletons else 0
        ),
    }
