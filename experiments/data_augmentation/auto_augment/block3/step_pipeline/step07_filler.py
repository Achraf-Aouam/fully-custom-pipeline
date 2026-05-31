from __future__ import annotations

import random
import re
from typing import Any, Dict, List, Optional

from auto_augment.block3.step_pipeline.contracts import (
    FactorySpec,
    FilledSample,
    GenerationTier,
    SkeletonRecord,
)


# ═══════════════════════════════════════════════════════════════════════════
#  Value selection helpers
# ═══════════════════════════════════════════════════════════════════════════


def _pick_value(factory: FactorySpec) -> Any:
    """Pick a random value from a factory's value list."""
    if not factory.values:
        return factory.placeholder_name  # emergency fallback: placeholder name itself
    sample = random.choice(factory.values)
    if (
        factory.tier == GenerationTier.CODE_GEN
        and isinstance(sample, dict)
        and factory.placeholder_name in sample
    ):
        return sample[factory.placeholder_name]
    return sample


def _pick_linked_values(factory: FactorySpec) -> Dict[str, Any]:
    """Pick a set of linked values from a code-gen factory.

    CODE_GEN factories store pre-generated dicts in their values list.
    """
    if not factory.values:
        return {}
    sample = random.choice(factory.values)
    if isinstance(sample, dict):
        return sample
    # If the values are not dicts, wrap the primary
    return {factory.placeholder_name: sample}


def _normalize_generated_value(value: Any, placeholder_name: str) -> str:
    """Normalize generated values before inserting them into templates."""
    if isinstance(value, dict):
        if placeholder_name in value:
            return str(value[placeholder_name])
        if len(value) == 1:
            return str(next(iter(value.values())))
    return str(value)


# ═══════════════════════════════════════════════════════════════════════════
#  Template filling
# ═══════════════════════════════════════════════════════════════════════════


def _find_all_placeholders(template: str) -> List[str]:
    """Find all unique placeholder names in a template."""
    return list(
        dict.fromkeys(re.findall(r"\{\{([A-Za-z0-9_]+)\}\}", template))
    )


def _replace_placeholder(
    text: str,
    name: str,
    value: str,
    *,
    consistent: bool = True,
) -> str:
    """Replace all occurrences of {{name}} with value.

    If consistent=True, all occurrences get the same value.
    If consistent=False, each occurrence gets a fresh value (caller must
    handle per-occurrence generation separately).
    """
    placeholder = "{{" + name + "}}"
    return text.replace(placeholder, str(value))


def fill_template(
    skeleton: SkeletonRecord,
    factories: Dict[str, FactorySpec],
    *,
    sample_id: int = 0,
) -> FilledSample:
    """Fill a skeleton template with generated values.

    Algorithm:
    1. Identify linked groups (CODE_GEN factories with linked_placeholders)
    2. For linked groups: generate one set of values, distribute to all members
    3. For consistent placeholders: generate one value, reuse everywhere
    4. For non-consistent placeholders: generate fresh per occurrence
    5. Build GT JSON from GT placeholders only
    """
    template = skeleton.template_text
    all_placeholder_names = _find_all_placeholders(template)

    # Track which placeholders are handled by linked groups
    linked_handled: set[str] = set()
    handled_groups: set[str] = set()
    generated_values: Dict[str, str] = {}

    # ── Phase 1: Handle linked groups ──────────────────────────────────
    for factory in factories.values():
        group_id = factory.linked_group_name or factory.placeholder_name
        if group_id in handled_groups:
            continue
        if factory.linked_placeholders and factory.tier == GenerationTier.CODE_GEN:
            linked_values = _pick_linked_values(factory)
            for linked_name, linked_val in linked_values.items():
                if linked_name in all_placeholder_names:
                    generated_values[linked_name] = _normalize_generated_value(
                        linked_val, linked_name
                    )
                    linked_handled.add(linked_name)
            handled_groups.add(group_id)

    # ── Phase 2: Handle remaining placeholders ─────────────────────────
    for ph_name in all_placeholder_names:
        if ph_name in linked_handled:
            continue

        factory = factories.get(ph_name)
        if factory is None:
            # No factory — check if we have a canonical value from the skeleton
            entry = skeleton.all_placeholders.get(ph_name)
            if entry and entry.canonical_value:
                generated_values[ph_name] = entry.canonical_value
            else:
                generated_values[ph_name] = f"[{ph_name}]"
            continue

        # Check consistency
        entry = skeleton.all_placeholders.get(ph_name)
        is_consistent = entry.consistent if entry else True

        if is_consistent:
            # Same value for all occurrences
            generated_values[ph_name] = _normalize_generated_value(
                _pick_value(factory), ph_name
            )
        else:
            # For non-consistent, we still generate one value here.
            # Per-occurrence variation would require a more complex approach
            # (replacing each occurrence individually). For now, generate
            # a random value per sample.
            generated_values[ph_name] = _normalize_generated_value(
                _pick_value(factory), ph_name
            )

    # ── Phase 3: Fill template ─────────────────────────────────────────
    filled_text = template
    for ph_name, value in generated_values.items():
        filled_text = _replace_placeholder(filled_text, ph_name, value)

    # ── Phase 4: Build GT JSON ─────────────────────────────────────────
    gt_json: Dict[str, Any] = {}
    for key in skeleton.gt_placeholders:
        if key in generated_values:
            gt_json[key] = generated_values[key]
        else:
            gt_json[key] = None  # nullable GT key not filled

    # Add missing target keys as null
    for key in skeleton.missing_target_keys:
        gt_json[key] = None

    # Non-GT values for inspection (not in GT JSON)
    non_gt_values: Dict[str, Any] = {}
    for key in skeleton.non_gt_placeholders:
        if key in generated_values:
            non_gt_values[key] = generated_values[key]

    return FilledSample(
        sample_id=sample_id,
        skeleton_doc_id=skeleton.doc_id,
        skeleton_source=skeleton.skeleton_source,
        corpus_name=skeleton.corpus_name,
        filled_text=filled_text,
        gt_json=gt_json,
        non_gt_values=non_gt_values,
        meta={
            "factories_used": len(factories),
            "placeholders_filled": len(generated_values),
            "gt_keys_emitted": len(gt_json),
        },
    )


def fill_template_batch(
    skeleton: SkeletonRecord,
    factories: Dict[str, FactorySpec],
    *,
    n_samples: int = 10,
) -> List[FilledSample]:
    """Generate multiple filled samples from one skeleton."""
    samples = []
    for i in range(n_samples):
        sample = fill_template(skeleton, factories, sample_id=i)
        samples.append(sample)
    return samples
