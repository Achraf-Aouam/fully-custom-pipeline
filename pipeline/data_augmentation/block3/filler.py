from __future__ import annotations

import random
import re
from typing import Any, Dict, List, Optional

from pipeline.data_augmentation.block3.contracts import (
    FactorySpec,
    FilledSample,
    GenerationTier,
    PlaceholderEntry,
    SkeletonRecord,
)
from pipeline.data_augmentation.block3.layout_perturbation import perturb_layout
from pipeline.data_augmentation.block3.realism import (
    apply_field_aware_ocr_noise_to_value,
    apply_ocr_noise,
    render_surface_value,
)
from pipeline.data_augmentation.block3.validation import (
    sanitize_known_placeholder_residue,
    validate_text_quality,
)


PLACEHOLDER_RE = re.compile(r"\{\{([A-Za-z0-9_]+)\}\}")


def _find_all_placeholders(text: str) -> List[str]:
    return PLACEHOLDER_RE.findall(text)


def _pick_value(factory: FactorySpec, *, rng: random.Random) -> Any:
    if not factory.values:
        return factory.placeholder_name
    return rng.choice(factory.values)


def _render_value(
    entry: Optional[PlaceholderEntry],
    value: Any,
    *,
    rng: random.Random,
    render_surface_forms: bool,
) -> str:
    if entry is None or not render_surface_forms:
        return "" if value is None else str(value)
    return render_surface_value(entry, value, rng=rng)


def fill_template(
    skeleton: SkeletonRecord,
    factories: Dict[str, FactorySpec],
    *,
    sample_id: int = 0,
    render_surface_forms: bool = False,
    apply_ocr_noise_to_text: bool = False,
    ocr_noise_level: float = 0.02,
    per_occurrence_variation: bool = False,
    apply_layout_perturbation: bool = False,
    layout_perturbation_intensity: float = 0.3,
    field_aware_ocr_noise: bool = False,
) -> FilledSample:
    # Sanitize template
    text, repair_count = sanitize_known_placeholder_residue(skeleton.template_text)
    rng = random.Random(f"{skeleton.doc_id}:{sample_id}")

    # Resolve linked groups first — pick the SAME index across all factories in a
    # linked group so values are index-aligned (required for code_gen and linked
    # hardcoded factories like linked_date).
    resolved_values: Dict[str, Any] = {}
    seen_groups: set[str] = set()
    for name, factory in factories.items():
        if factory.linked_group_name and factory.tier in (GenerationTier.CODE_GEN, GenerationTier.HARDCODED):
            if factory.linked_group_name in seen_groups:
                continue
            seen_groups.add(factory.linked_group_name)
            group_factories = {
                ln: factories[ln]
                for ln in factory.linked_placeholders
                if ln in factories and factories[ln].values
            }
            if not group_factories:
                continue
            min_len = min(len(f.values) for f in group_factories.values())
            if min_len == 0:
                continue
            idx = rng.randrange(min_len)
            for ln, lf in group_factories.items():
                resolved_values[ln] = lf.values[idx % len(lf.values)]

    # Resolve remaining placeholders
    all_placeholder_names = _find_all_placeholders(text)
    for name in all_placeholder_names:
        if name in resolved_values:
            continue
        factory = factories.get(name)
        if factory:
            resolved_values[name] = _pick_value(factory, rng=rng)

    canonical_values = {
        name: value for name, value in resolved_values.items()
    }
    placeholder_entries = skeleton.all_placeholders

    def _render_for_text(entry: Optional[PlaceholderEntry], value: Any) -> str:
        rendered = _render_value(
            entry,
            value,
            rng=rng,
            render_surface_forms=render_surface_forms,
        )
        if field_aware_ocr_noise:
            return apply_field_aware_ocr_noise_to_value(rendered, entry, rng=rng)
        return rendered

    # Replace placeholders in text
    if per_occurrence_variation:
        for name in all_placeholder_names:
            placeholder = "{{" + name + "}}"
            if name not in canonical_values:
                continue
            value = canonical_values[name]
            entry = placeholder_entries.get(name)
            while placeholder in text:
                # Keep one semantic value per placeholder per sample so the
                # markdown stays aligned with GT JSON. Per-occurrence variation
                # only changes the rendered surface form (case, date format,
                # spacing, OCR-like surface differences), not the underlying
                # chosen value.
                rendered = _render_for_text(entry, value)
                text = text.replace(placeholder, rendered, 1)
    else:
        for name, value in canonical_values.items():
            entry = placeholder_entries.get(name)
            rendered = _render_for_text(entry, value)
            text = text.replace("{{" + name + "}}", rendered)

    if apply_ocr_noise_to_text and not field_aware_ocr_noise:
        text = apply_ocr_noise(text, rng=rng, level=ocr_noise_level)

    if apply_layout_perturbation:
        text = perturb_layout(text, rng=rng, intensity=layout_perturbation_intensity)

    unresolved_placeholders = _find_all_placeholders(text)

    # Build GT JSON from GT placeholders only
    gt_json: Dict[str, Any] = {}
    for name in skeleton.gt_placeholders:
        if name in canonical_values:
            gt_json[name] = canonical_values[name]

    # Add missing target keys as null
    for key in skeleton.missing_target_keys:
        if key not in gt_json:
            gt_json[key] = None

    # Non-GT values for inspection
    non_gt_values = {
        name: canonical_values.get(name)
        for name in skeleton.non_gt_placeholders
        if name in canonical_values
    }

    # Validate
    quality = validate_text_quality(text)
    quarantined = not quality["valid"]
    quarantine_reasons: list[str] = []
    if quarantined:
        quarantine_reasons.extend(quality["text_quality_warnings"])

    # F8: quarantine samples where GT placeholders used generic fallback
    generic_fallback_gt = [
        name for name in skeleton.gt_placeholders
        if name in factories
        and factories[name].fallback_used
        and factories[name].generation_note.startswith("Generic fallback")
    ]
    if generic_fallback_gt:
        quarantined = True
        quarantine_reasons.append(
            f"generic fallback for GT fields: {', '.join(sorted(generic_fallback_gt))}"
        )

    meta = {
        "prefill_repair_count": repair_count,
        "resolved_placeholder_count": len(canonical_values),
        "unresolved_placeholders": unresolved_placeholders,
        "render_validation": quality,
        "quarantined": quarantined,
        "quarantine_reason": (
            "; ".join(quarantine_reasons) if quarantined else None
        ),
        "render_surface_forms": render_surface_forms,
        "apply_ocr_noise": apply_ocr_noise_to_text,
        "field_aware_ocr_noise": field_aware_ocr_noise,
        "per_occurrence_variation": per_occurrence_variation,
        "apply_layout_perturbation": apply_layout_perturbation,
    }

    return FilledSample(
        sample_id=sample_id,
        skeleton_doc_id=skeleton.doc_id,
        skeleton_source=skeleton.skeleton_source,
        corpus_name=skeleton.corpus_name,
        filled_text=text,
        gt_json=gt_json,
        non_gt_values=non_gt_values,
        meta=meta,
    )


def fill_template_batch(
    skeleton: SkeletonRecord,
    factories: Dict[str, FactorySpec],
    *,
    n_samples: int = 10,
    render_surface_forms: bool = False,
    apply_ocr_noise_to_text: bool = False,
    ocr_noise_level: float = 0.02,
    per_occurrence_variation: bool = False,
    apply_layout_perturbation: bool = False,
    layout_perturbation_intensity: float = 0.3,
    field_aware_ocr_noise: bool = False,
) -> List[FilledSample]:
    return [
        fill_template(
            skeleton,
            factories,
            sample_id=i,
            render_surface_forms=render_surface_forms,
            apply_ocr_noise_to_text=apply_ocr_noise_to_text,
            ocr_noise_level=ocr_noise_level,
            per_occurrence_variation=per_occurrence_variation,
            apply_layout_perturbation=apply_layout_perturbation,
            layout_perturbation_intensity=layout_perturbation_intensity,
            field_aware_ocr_noise=field_aware_ocr_noise,
        )
        for i in range(n_samples)
    ]
