from __future__ import annotations

import json
import math
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pipeline.data_augmentation.block2.placeholder_map import (
    extract_placeholder_names,
    synthesize_placeholder_detail,
)
from pipeline.data_augmentation.block3.bag_of_words import (
    generate_bag_of_words_batch,
    generate_bag_of_words_batched,
)
from pipeline.data_augmentation.block3.code_gen import generate_code_factory
from pipeline.data_augmentation.block3.entity_bundles import (
    build_entity_factories,
    detect_entity_groups,
)
from pipeline.data_augmentation.block3.contracts import (
    Block3Config,
    FactorySpec,
    GenerationTier,
    PlaceholderEntry,
    SandboxPolicy,
    SkeletonRecord,
)
from pipeline.data_augmentation.block3.factory_cache import (
    CacheContext,
    FactoryCache,
    build_cache_key,
)
from pipeline.data_augmentation.block3.filler import fill_template_batch
from pipeline.data_augmentation.block3.semantic_validation import run_semantic_checks
from pipeline.data_augmentation.block3.hardcoded_factories import (
    build_fallback_factory,
    build_hardcoded_factory,
    build_linked_date_factory,
    _detect_temporal_role,
)
from pipeline.data_augmentation.block3.triage import (
    extract_placeholder_refs,
    is_codegen_rule_text,
    triage_skeleton,
)
from pipeline.data_augmentation.llm_client import LLMClient
from pipeline.data_augmentation.prompt_utils import collect_prompt_versions


def _dump_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _dump_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_skeleton_source(pmap: Dict[str, Any]) -> str:
    source = str(pmap.get("skeleton_source", "block2")).strip()
    return source or "block2"


def _config_to_manifest(config: Block3Config) -> Dict[str, Any]:
    manifest_config: Dict[str, Any] = {}
    for config_field in fields(Block3Config):
        value = getattr(config, config_field.name)
        if isinstance(value, tuple):
            manifest_config[config_field.name] = list(value)
        else:
            manifest_config[config_field.name] = value
    return manifest_config


def _prompt_files(prompts_dir: Path, config: Block3Config) -> Dict[str, Path]:
    return {
        "triage": prompts_dir / "triage_prompt.txt",
        "bag_of_words": (
            Path(config.bow_prompt_path)
            if config.bow_prompt_path
            else prompts_dir / "bag_of_words_prompt.txt"
        ),
        "code_gen": (
            Path(config.codegen_prompt_path)
            if config.codegen_prompt_path
            else prompts_dir / "code_gen_prompt.txt"
        ),
    }


def _run_mode(config: Block3Config) -> str:
    return "validation" if config.no_llm else "diversified"


def _doc_key(corpus_name: str, doc_id: str, skeleton_source: str) -> str:
    return f"{corpus_name}::{doc_id}::{skeleton_source}"


def _doc_dir(run_dir: Path, corpus_name: str, doc_id: str, skeleton_source: str) -> Path:
    return run_dir / corpus_name / f"{doc_id}_{skeleton_source}"


def _cache_context(
    *,
    model: str,
    tier: GenerationTier,
    prompt_sha: str,
    sandbox_policy: str,
) -> CacheContext:
    return CacheContext(
        model=model,
        tier=tier.value,
        sandbox_policy=sandbox_policy,
        prompt_sha256=prompt_sha,
    )


def _build_linked_groups(
    skeleton: SkeletonRecord,
    assignments: Dict[str, GenerationTier],
) -> Dict[str, Dict[str, PlaceholderEntry]]:
    groups: Dict[str, Dict[str, PlaceholderEntry]] = {}
    assigned_to_group: Dict[str, str] = {}
    group_counter = 0

    codegen_names = {
        name for name, tier in assignments.items()
        if tier == GenerationTier.CODE_GEN
    }
    placeholder_names = list(skeleton.all_placeholders.keys())

    for name in codegen_names:
        entry = skeleton.all_placeholders.get(name)
        if not entry:
            continue
        linked_names = {name}
        for rule in entry.rules:
            if is_codegen_rule_text(rule):
                refs = extract_placeholder_refs(rule, placeholder_names)
                linked_names.update(refs & codegen_names)
        if len(linked_names) <= 1:
            continue
        existing_group = next((assigned_to_group[n] for n in linked_names if n in assigned_to_group), None)
        if existing_group:
            for n in linked_names:
                if n in skeleton.all_placeholders:
                    groups[existing_group][n] = skeleton.all_placeholders[n]
                    assigned_to_group[n] = existing_group
        else:
            group_name = f"linked_group_{group_counter}"
            group_counter += 1
            groups[group_name] = {}
            for n in linked_names:
                if n in skeleton.all_placeholders:
                    groups[group_name][n] = skeleton.all_placeholders[n]
                    assigned_to_group[n] = group_name

    for rule in skeleton.global_rules:
        if not is_codegen_rule_text(rule):
            continue
        linked = extract_placeholder_refs(rule, placeholder_names) & codegen_names
        if len(linked) <= 1:
            continue
        existing_group = next((assigned_to_group[n] for n in linked if n in assigned_to_group), None)
        if existing_group:
            for n in linked:
                if n in skeleton.all_placeholders:
                    groups[existing_group][n] = skeleton.all_placeholders[n]
                    assigned_to_group[n] = existing_group
        else:
            group_name = f"linked_group_{group_counter}"
            group_counter += 1
            groups[group_name] = {}
            for n in linked:
                if n in skeleton.all_placeholders:
                    groups[group_name][n] = skeleton.all_placeholders[n]
                    assigned_to_group[n] = group_name

    for name in codegen_names:
        if name not in assigned_to_group and name in skeleton.all_placeholders:
            group_name = f"linked_group_{group_counter}"
            group_counter += 1
            groups[group_name] = {name: skeleton.all_placeholders[name]}
            assigned_to_group[name] = group_name

    return groups


def _ensure_template_placeholder_coverage(
    skeleton: SkeletonRecord,
) -> tuple[SkeletonRecord, Dict[str, Any]]:
    template_names = extract_placeholder_names(skeleton.template_text)
    mapped_names = set(skeleton.all_placeholders.keys())
    missing_names = [name for name in template_names if name not in mapped_names]
    if not missing_names:
        return skeleton, {
            "template_placeholder_names": template_names,
            "missing_from_map": [],
            "synthesized_placeholders": [],
        }

    synthesized = dict(skeleton.non_gt_placeholders)
    for name in missing_names:
        synthesized[name] = PlaceholderEntry.from_dict(
            synthesize_placeholder_detail(
                name,
                source="block3_template_sync",
                confidence=0.3,
                provenance={"strategy": "block3_template_sync"},
            ),
            is_gt=False,
        )

    updated = SkeletonRecord(
        doc_id=skeleton.doc_id,
        corpus_name=skeleton.corpus_name,
        skeleton_source=skeleton.skeleton_source,
        template_text=skeleton.template_text,
        placeholder_map=skeleton.placeholder_map,
        gt_placeholders=dict(skeleton.gt_placeholders),
        non_gt_placeholders=synthesized,
        missing_target_keys=dict(skeleton.missing_target_keys),
        global_rules=list(skeleton.global_rules),
    )
    return updated, {
        "template_placeholder_names": template_names,
        "missing_from_map": missing_names,
        "synthesized_placeholders": missing_names,
    }


def _matches_override_rule(name: str, entry: PlaceholderEntry, rule: Dict[str, Any]) -> bool:
    if rule.get("name_regex") and not re.search(str(rule["name_regex"]), name):
        return False
    if rule.get("name_equals") and str(rule["name_equals"]) != name:
        return False
    if rule.get("source") and str(rule["source"]) != entry.source:
        return False
    if rule.get("value_type") and str(rule["value_type"]).casefold() != entry.value_type.casefold():
        return False
    return True


def _apply_tier_overrides(
    assignments: Dict[str, GenerationTier],
    skeleton: SkeletonRecord,
    config: Block3Config,
) -> Dict[str, GenerationTier]:
    if not config.tier_override_rules:
        return assignments
    updated = dict(assignments)
    for name, entry in skeleton.all_placeholders.items():
        for rule in config.tier_override_rules:
            if not _matches_override_rule(name, entry, rule):
                continue
            updated[name] = GenerationTier(str(rule["tier"]))
            break
    return updated


def _record_factory_metrics(factories: Dict[str, FactorySpec]) -> Dict[str, Any]:
    fallback_by_tier: Counter[str] = Counter()
    total_by_tier: Counter[str] = Counter()
    cache_hits = 0
    for factory in factories.values():
        total_by_tier[factory.tier.value] += 1
        if factory.fallback_used:
            fallback_by_tier[factory.tier.value] += 1
        if factory.provenance.get("cache_hit"):
            cache_hits += 1
    fallback_placeholders = sorted(
        name for name, factory in factories.items() if factory.fallback_used
    )
    return {
        "total_factories": len(factories),
        "factories_by_tier": dict(total_by_tier),
        "fallback_by_tier": dict(fallback_by_tier),
        "fallback_placeholders": fallback_placeholders,
        "fallback_rate_pct": round(
            len(fallback_placeholders) / len(factories) * 100, 1
        ) if factories else 0.0,
        "cache_hit_count": cache_hits,
    }


def _record_variation_metrics(
    skeleton: SkeletonRecord,
    samples: Sequence[Any],
) -> Dict[str, Any]:
    emitted_samples = [sample for sample in samples if not sample.meta.get("quarantined")]
    variable_entries = {
        name: entry for name, entry in skeleton.all_placeholders.items()
        if not entry.consistent
    }
    if not variable_entries or not emitted_samples:
        return {
            "variable_placeholders": 0,
            "non_canonical_variable_placeholders": 0,
            "non_canonical_variation_rate_pct": 0.0,
            "per_placeholder": {},
        }

    per_placeholder: Dict[str, Dict[str, Any]] = {}
    for name, entry in variable_entries.items():
        values = []
        for sample in emitted_samples:
            if name in sample.gt_json:
                values.append(sample.gt_json[name])
            elif name in sample.non_gt_values:
                values.append(sample.non_gt_values[name])
        if not values:
            continue
        unique_values = sorted({str(value) for value in values if value is not None})
        canonical_value = None if entry.canonical_value is None else str(entry.canonical_value)
        per_placeholder[name] = {
            "sample_count": len(values),
            "unique_value_count": len(unique_values),
            "unique_values_preview": unique_values[:10],
            "canonical_value": canonical_value,
            "has_non_canonical_value": any(value != canonical_value for value in unique_values),
        }

    changed = sum(
        1 for stats in per_placeholder.values() if stats["has_non_canonical_value"]
    )
    return {
        "variable_placeholders": len(per_placeholder),
        "non_canonical_variable_placeholders": changed,
        "non_canonical_variation_rate_pct": round(
            changed / len(per_placeholder) * 100, 1
        ) if per_placeholder else 0.0,
        "per_placeholder": per_placeholder,
    }


def _record_dataset_metrics(
    skeleton: SkeletonRecord,
    samples: Sequence[Any],
) -> Dict[str, Any]:
    """Compute dataset-grade diversity metrics: unique rates, entropy, duplicates."""
    emitted = [s for s in samples if not s.meta.get("quarantined")]
    if not emitted:
        return {
            "unique_input_count": 0,
            "unique_output_count": 0,
            "duplicate_input_rate_pct": 0.0,
            "duplicate_output_rate_pct": 0.0,
            "per_placeholder_entropy": {},
            "avg_unique_values_per_placeholder": 0.0,
        }

    input_texts = [s.filled_text for s in emitted]
    output_jsons = [json.dumps(s.gt_json, sort_keys=True, ensure_ascii=False) for s in emitted]
    unique_inputs = len(set(input_texts))
    unique_outputs = len(set(output_jsons))
    total = len(emitted)

    # Per-placeholder Shannon entropy
    variable_entries = {
        name: entry for name, entry in skeleton.all_placeholders.items()
        if not entry.consistent
    }
    per_placeholder_entropy: Dict[str, float] = {}
    unique_counts: List[int] = []
    for name, entry in variable_entries.items():
        values = []
        for s in emitted:
            if name in s.gt_json:
                values.append(str(s.gt_json[name]))
            elif name in s.non_gt_values:
                values.append(str(s.non_gt_values[name]))
        if not values:
            continue
        counts = Counter(values)
        n = len(values)
        entropy = -sum((c / n) * math.log2(c / n) for c in counts.values() if c > 0)
        per_placeholder_entropy[name] = round(entropy, 4)
        unique_counts.append(len(counts))

    return {
        "unique_input_count": unique_inputs,
        "unique_output_count": unique_outputs,
        "duplicate_input_rate_pct": round((total - unique_inputs) / total * 100, 1) if total else 0.0,
        "duplicate_output_rate_pct": round((total - unique_outputs) / total * 100, 1) if total else 0.0,
        "per_placeholder_entropy": per_placeholder_entropy,
        "avg_unique_values_per_placeholder": round(
            sum(unique_counts) / len(unique_counts), 2
        ) if unique_counts else 0.0,
    }


def _usage_totals(usage_records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    totals_by_model: Dict[str, Dict[str, float]] = defaultdict(
        lambda: {
            "call_count": 0,
            "attempt_count": 0,
            "elapsed_s": 0.0,
            "prompt_chars": 0,
            "response_chars": 0,
        }
    )
    for usage in usage_records:
        model = usage["model"]
        totals_by_model[model]["call_count"] += int(usage.get("call_count", 0))
        totals_by_model[model]["attempt_count"] += int(usage.get("attempt_count", 0))
        totals_by_model[model]["elapsed_s"] += float(usage.get("elapsed_s", 0.0))
        totals_by_model[model]["prompt_chars"] += int(usage.get("prompt_chars", 0))
        totals_by_model[model]["response_chars"] += int(usage.get("response_chars", 0))

    return {
        "models": {
            model: {
                **stats,
                "elapsed_s": round(stats["elapsed_s"], 3),
            }
            for model, stats in totals_by_model.items()
        },
        "total_call_count": sum(stats["call_count"] for stats in totals_by_model.values()),
        "total_attempt_count": sum(stats["attempt_count"] for stats in totals_by_model.values()),
        "total_elapsed_s": round(sum(stats["elapsed_s"] for stats in totals_by_model.values()), 3),
        "total_prompt_chars": sum(stats["prompt_chars"] for stats in totals_by_model.values()),
        "total_response_chars": sum(stats["response_chars"] for stats in totals_by_model.values()),
    }


def _summarize_attempts(model: str, tier: str, stats: Dict[str, Any]) -> Dict[str, Any]:
    attempts = stats.get("attempts", [])
    return {
        "model": model,
        "tier": tier,
        "call_count": sum(1 for attempt in attempts if "prompt_chars" in attempt or "response_chars" in attempt),
        "attempt_count": len(attempts),
        "elapsed_s": round(sum(float(attempt.get("elapsed_s", 0.0)) for attempt in attempts), 3),
        "prompt_chars": sum(int(attempt.get("prompt_chars", 0)) for attempt in attempts),
        "response_chars": sum(int(attempt.get("response_chars", 0)) for attempt in attempts),
        "fallback_reason": stats.get("fallback_reason"),
    }


def _serialize_result(result: Dict[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in result.items() if key != "samples"}


def _load_existing_result(doc_dir: Path) -> Optional[Dict[str, Any]]:
    result_path = doc_dir / "result.json"
    if not result_path.is_file():
        return None
    return _load_json(result_path)


def _write_run_state(run_dir: Path, all_results: Dict[str, List[Dict[str, Any]]]) -> None:
    completed_doc_keys = sorted(
        _doc_key(result["corpus_name"], result["doc_id"], result["skeleton_source"])
        for corpus_results in all_results.values()
        for result in corpus_results
    )
    _dump_json(
        run_dir / "run_state.json",
        {
            "completed_doc_keys": completed_doc_keys,
            "completed_doc_count": len(completed_doc_keys),
        },
    )


def load_block2_skeletons(
    run_dir: Path,
    *,
    corpora: Sequence[str],
    max_docs_per_corpus: Optional[int] = None,
) -> Dict[str, List[SkeletonRecord]]:
    skeletons: Dict[str, List[SkeletonRecord]] = {}
    for corpus in corpora:
        corpus_dir = run_dir / corpus
        if not corpus_dir.is_dir():
            continue
        corpus_skeletons: List[SkeletonRecord] = []
        for doc_dir in sorted(corpus_dir.iterdir()):
            if not doc_dir.is_dir():
                continue
            if max_docs_per_corpus and len(corpus_skeletons) >= max_docs_per_corpus:
                break
            template_path = doc_dir / "template_v4.md"
            pmap_path = doc_dir / "placeholder_map.json"
            if not template_path.is_file() or not pmap_path.is_file():
                continue
            template_text = template_path.read_text(encoding="utf-8")
            pmap = _load_json(pmap_path)

            gt_placeholders: Dict[str, PlaceholderEntry] = {}
            for name, data in pmap.get("gt_placeholders", {}).items():
                gt_placeholders[name] = PlaceholderEntry.from_dict(data, is_gt=True)

            non_gt_placeholders: Dict[str, PlaceholderEntry] = {}
            for name, data in pmap.get("non_gt_placeholders", {}).items():
                non_gt_placeholders[name] = PlaceholderEntry.from_dict(data, is_gt=False)

            corpus_skeletons.append(
                SkeletonRecord(
                    doc_id=doc_dir.name,
                    corpus_name=corpus,
                    skeleton_source=_resolve_skeleton_source(pmap),
                    template_text=template_text,
                    placeholder_map=pmap,
                    gt_placeholders=gt_placeholders,
                    non_gt_placeholders=non_gt_placeholders,
                    missing_target_keys=pmap.get("missing_target_keys", {}),
                    global_rules=pmap.get("global_rules", []),
                )
            )
        if corpus_skeletons:
            skeletons[corpus] = corpus_skeletons
    return skeletons


def _process_codegen_group(
    group_name: str,
    group_entries: Dict[str, PlaceholderEntry],
    *,
    skeleton: SkeletonRecord,
    config: Block3Config,
    client: LLMClient,
    prompt_files: Dict[str, Path],
    prompt_shas: Dict[str, str],
    cache: Optional[FactoryCache],
) -> Tuple[Dict[str, FactorySpec], List[Dict[str, Any]]]:
    """Process a single codegen linked group. Returns (factories, usage_records)."""
    group_factories: Dict[str, FactorySpec] = {}
    group_usage: List[Dict[str, Any]] = []

    print(
        f"         CodeGen: group '{group_name}'"
        f" -> {list(group_entries)}",
        flush=True,
    )
    context = _cache_context(
        model=config.codegen_model,
        tier=GenerationTier.CODE_GEN,
        prompt_sha=prompt_shas["code_gen"],
        sandbox_policy=config.sandbox_policy,
    )
    canonical_signature = "|".join(
        f"{name}={group_entries[name].canonical_value or ''}"
        for name in sorted(group_entries)
    )
    group_desc = "|".join(
        f"{n}:{group_entries[n].description[:50]}" for n in sorted(group_entries)
    )
    group_rules = "|".join(
        r for n in sorted(group_entries) for r in group_entries[n].rules
    )
    cache_key = build_cache_key(
        group_name,
        "codegen_group",
        canonical_signature,
        context,
        description=group_desc,
        rules_text=group_rules,
        corpus_name=skeleton.corpus_name,
    )
    cached = cache.get(cache_key) if cache else None
    if cached:
        for name in group_entries:
            per_name_values = [
                sample[name] if isinstance(sample, dict) and name in sample
                else sample
                for sample in cached.values
            ]
            cloned = FactorySpec(
                placeholder_name=name,
                tier=GenerationTier.CODE_GEN,
                value_type=group_entries[name].value_type,
                values=per_name_values,
                code=cached.code,
                linked_placeholders=list(group_entries.keys()),
                linked_group_name=group_name,
                model_used=cached.model_used,
                generation_note=cached.generation_note,
                fallback_used=cached.fallback_used,
                provenance={
                    **dict(cached.provenance),
                    "factory_origin": "codegen_cache",
                },
            )
            group_factories[name] = cloned
        return group_factories, group_usage

    codegen_debug_dir = (
        Path(config.output_dir) / "_debug_codegen"
        / f"{skeleton.corpus_name}_{skeleton.doc_id}"
    )
    codegen_n_samples = max(config.samples_per_skeleton * 2, 50)
    factories_result, code_stats = generate_code_factory(
        group_entries,
        group_name=group_name,
        client=client,
        model=config.codegen_model,
        prompt_path=prompt_files["code_gen"],
        global_rules=skeleton.global_rules,
        sandbox_policy=SandboxPolicy(config.sandbox_policy),
        sandbox_timeout_s=config.sandbox_timeout_s,
        max_retries=config.sandbox_max_retries,
        debug_dir=codegen_debug_dir,
        n_samples=codegen_n_samples,
    )
    group_usage.append(
        _summarize_attempts(config.codegen_model, GenerationTier.CODE_GEN.value, code_stats)
    )
    first_factory = next(iter(factories_result.values()))
    if cache:
        n_vals = min(
            (len(f.values) for f in factories_result.values() if f.values),
            default=0,
        )
        sample_dicts = [
            {n: factories_result[n].values[i] for n in factories_result if factories_result[n].values}
            for i in range(n_vals)
        ]
        cache_factory = FactorySpec(
            placeholder_name=group_name,
            tier=GenerationTier.CODE_GEN,
            value_type="codegen_group",
            values=sample_dicts,
            code=first_factory.code,
            linked_placeholders=list(group_entries.keys()),
            linked_group_name=group_name,
            model_used=first_factory.model_used,
            generation_note=first_factory.generation_note,
            fallback_used=first_factory.fallback_used,
        )
        cache.put(cache_key, cache_factory)
    for name, factory in factories_result.items():
        factory.provenance.update({
            "factory_origin": "llm_code_gen",
            "linked_group_name": group_name,
            "cache_key": cache_key,
        })
        group_factories[name] = factory

    return group_factories, group_usage


def _run_bow_phase(
    pending_bow_entries: Dict[str, PlaceholderEntry],
    *,
    config: Block3Config,
    client: LLMClient,
    prompt_files: Dict[str, Path],
    prompt_shas: Dict[str, str],
    cache: Optional[FactoryCache],
    corpus_name: str = "",
    bow_seed_values: Optional[Dict[str, List[str]]] = None,
) -> Tuple[Dict[str, FactorySpec], List[Dict[str, Any]]]:
    """Run the BOW batch and return (factories, usage_records)."""
    bow_factories_out: Dict[str, FactorySpec] = {}
    bow_usage: List[Dict[str, Any]] = []

    print(
        f"         BOW: {len(pending_bow_entries)} placeholders"
        f" ->{list(pending_bow_entries)}",
        flush=True,
    )
    if config.batch_bow_calls:
        bow_factories, bow_stats = generate_bag_of_words_batched(
            pending_bow_entries,
            client=client,
            model=config.bow_model,
            prompt_path=prompt_files["bag_of_words"],
            max_retries=config.bow_max_retries,
            retry_backoff_s=config.bow_retry_backoff_s,
            max_workers=config.llm_max_workers,
            corpus_name=corpus_name,
            bow_seed_values=bow_seed_values,
        )
    else:
        bow_factories, bow_stats = generate_bag_of_words_batch(
            pending_bow_entries,
            client=client,
            model=config.bow_model,
            prompt_path=prompt_files["bag_of_words"],
            max_retries=config.bow_max_retries,
            retry_backoff_s=config.bow_retry_backoff_s,
            max_workers=config.llm_max_workers,
            corpus_name=corpus_name,
            bow_seed_values=bow_seed_values,
        )
    for name, factory in bow_factories.items():
        entry = pending_bow_entries[name]
        context = _cache_context(
            model=config.bow_model,
            tier=GenerationTier.BAG_OF_WORDS,
            prompt_sha=prompt_shas["bag_of_words"],
            sandbox_policy=config.sandbox_policy,
        )
        cache_key = build_cache_key(
            name,
            entry.value_type,
            None if entry.canonical_value is None else str(entry.canonical_value),
            context,
            description=entry.description[:80],
            rules_text=";".join(entry.rules)[:80],
            corpus_name=corpus_name,
        )
        factory.provenance.update({
            "factory_origin": "llm_bag_of_words",
            "placeholder_origin": entry.provenance.get("strategy", entry.source),
            "cache_key": cache_key,
        })
        bow_factories_out[name] = factory
        bow_usage.append(
            _summarize_attempts(config.bow_model, GenerationTier.BAG_OF_WORDS.value, bow_stats[name])
        )
        if cache:
            cache.put(cache_key, factory)

    return bow_factories_out, bow_usage


def _run_codegen_phase(
    linked_groups: Dict[str, Dict[str, PlaceholderEntry]],
    *,
    skeleton: SkeletonRecord,
    config: Block3Config,
    client: LLMClient,
    prompt_files: Dict[str, Path],
    prompt_shas: Dict[str, str],
    cache: Optional[FactoryCache],
) -> Tuple[Dict[str, FactorySpec], List[Dict[str, Any]]]:
    """Run all codegen groups and return (factories, usage_records)."""
    codegen_factories: Dict[str, FactorySpec] = {}
    codegen_usage: List[Dict[str, Any]] = []

    effective_workers = min(config.llm_max_workers, len(linked_groups)) if config.llm_max_workers > 1 else 1

    if effective_workers <= 1:
        for group_name, group_entries in linked_groups.items():
            gf, gu = _process_codegen_group(
                group_name, group_entries,
                skeleton=skeleton, config=config, client=client,
                prompt_files=prompt_files, prompt_shas=prompt_shas, cache=cache,
            )
            codegen_factories.update(gf)
            codegen_usage.extend(gu)
    else:
        with ThreadPoolExecutor(max_workers=effective_workers) as executor:
            future_to_group = {
                executor.submit(
                    _process_codegen_group,
                    group_name, group_entries,
                    skeleton=skeleton, config=config, client=client,
                    prompt_files=prompt_files, prompt_shas=prompt_shas, cache=cache,
                ): group_name
                for group_name, group_entries in linked_groups.items()
            }
            for future in as_completed(future_to_group):
                gf, gu = future.result()
                codegen_factories.update(gf)
                codegen_usage.extend(gu)

    return codegen_factories, codegen_usage


def process_skeleton(
    skeleton: SkeletonRecord,
    *,
    config: Block3Config,
    client: Optional[LLMClient],
    prompt_files: Dict[str, Path],
    cache: Optional[FactoryCache],
) -> Dict[str, Any]:
    skeleton_for_fill = skeleton
    template_coverage = {
        "template_placeholder_names": extract_placeholder_names(skeleton.template_text),
        "missing_from_map": [],
        "synthesized_placeholders": [],
    }
    if config.synthesize_missing_placeholders:
        skeleton_for_fill, template_coverage = _ensure_template_placeholder_coverage(
            skeleton
        )

    prompt_versions = collect_prompt_versions(prompt_files)
    prompt_shas = {version.step: version.sha256 for version in prompt_versions}

    assignments = triage_skeleton(skeleton_for_fill)
    assignments = _apply_tier_overrides(assignments, skeleton_for_fill, config)
    tier_assignments = {name: tier.value for name, tier in assignments.items()}
    _tier_counts = Counter(tier.value for tier in assignments.values())
    print(
        "         triage: " + "  ".join(
            f"{tier}={count}" for tier, count in sorted(_tier_counts.items())
        ),
        flush=True,
    )

    factories: Dict[str, FactorySpec] = {}
    usage_records: List[Dict[str, Any]] = []

    # F3: Entity coherence — detect entity groups and pre-generate linked bundles
    entity_groups = detect_entity_groups(skeleton_for_fill)
    if entity_groups:
        entity_rng = random.Random(f"{skeleton.doc_id}:entity_bundles:{config.seed}")
        entity_factories = build_entity_factories(
            skeleton_for_fill,
            entity_groups,
            n_values=max(config.samples_per_skeleton * 5, 50),
            rng=entity_rng,
        )
        for name, factory in entity_factories.items():
            factories[name] = factory
        if entity_factories:
            print(
                f"         entity bundles: {list(entity_groups.keys())} "
                f"-> {list(entity_factories.keys())}",
                flush=True,
            )

    for name, tier in assignments.items():
        if tier != GenerationTier.PASSTHROUGH:
            continue
        entry = skeleton_for_fill.all_placeholders.get(name)
        if not entry:
            continue
        value = entry.canonical_value if entry.canonical_value is not None else name
        factories[name] = FactorySpec(
            placeholder_name=name,
            tier=GenerationTier.PASSTHROUGH,
            value_type=entry.value_type,
            values=[value],
            generation_note="Passthrough factory",
            provenance={
                "factory_origin": "passthrough",
                "placeholder_origin": entry.provenance.get("strategy", entry.source),
            },
        )

    for name, tier in assignments.items():
        if tier != GenerationTier.HARDCODED:
            continue
        entry = skeleton_for_fill.all_placeholders.get(name)
        if not entry:
            continue

        context = _cache_context(
            model="hardcoded",
            tier=GenerationTier.HARDCODED,
            prompt_sha="none",
            sandbox_policy=config.sandbox_policy,
        )
        cache_key = build_cache_key(
            name,
            entry.value_type,
            None if entry.canonical_value is None else str(entry.canonical_value),
            context,
            description=entry.description[:80],
            rules_text=";".join(entry.rules)[:80],
            corpus_name=skeleton.corpus_name,
        )
        cached = cache.get(cache_key) if cache else None
        if cached:
            cached.provenance.update({
                "factory_origin": "hardcoded_cache",
                "placeholder_origin": entry.provenance.get("strategy", entry.source),
            })
            factories[name] = cached
            continue

        factory = build_hardcoded_factory(entry)
        if not factory:
            continue
        factory.provenance.update({
            "factory_origin": "hardcoded",
            "placeholder_origin": entry.provenance.get("strategy", entry.source),
        })
        factories[name] = factory
        if cache:
            cache.put(cache_key, factory)

    # Replace independently-built date factories with a linked temporal factory
    # when anchor/follower date name pairs are detected (e.g. date_commande / date_expedition).
    hardcoded_date_names = [
        name for name, tier in assignments.items()
        if tier == GenerationTier.HARDCODED
        and name in factories
        and (
            "date" in name.lower()
            or (
                skeleton_for_fill.all_placeholders.get(name) is not None
                and skeleton_for_fill.all_placeholders[name].value_type.lower() == "date"
            )
        )
    ]
    anchors = [n for n in hardcoded_date_names if _detect_temporal_role(n) == "anchor"]
    followers = [n for n in hardcoded_date_names if _detect_temporal_role(n) == "follower"]
    if anchors and followers:
        linked_names = anchors + followers
        linked = build_linked_date_factory(linked_names, anchor_name=anchors[0])
        for name, factory in linked.items():
            factory.provenance.update({"factory_origin": "linked_date_hardcoded"})
            factories[name] = factory

    bow_entries = {
        name: skeleton_for_fill.all_placeholders[name]
        for name, tier in assignments.items()
        if tier == GenerationTier.BAG_OF_WORDS and name in skeleton_for_fill.all_placeholders
    }
    pending_bow_entries: Dict[str, PlaceholderEntry] = {}
    for name, entry in bow_entries.items():
        context = _cache_context(
            model=config.bow_model,
            tier=GenerationTier.BAG_OF_WORDS,
            prompt_sha=prompt_shas["bag_of_words"],
            sandbox_policy=config.sandbox_policy,
        )
        cache_key = build_cache_key(
            name,
            entry.value_type,
            None if entry.canonical_value is None else str(entry.canonical_value),
            context,
            description=entry.description[:80],
            rules_text=";".join(entry.rules)[:80],
            corpus_name=skeleton.corpus_name,
        )
        cached = cache.get(cache_key) if cache else None
        if cached:
            cached.provenance.update({
                "factory_origin": "bag_of_words_cache",
                "placeholder_origin": entry.provenance.get("strategy", entry.source),
            })
            factories[name] = cached
        else:
            pending_bow_entries[name] = entry

    # Pre-seed BOW factories from LLM-gen bow_seed_values (no LLM call needed).
    # This must happen BEFORE the no_llm gate so seeded entries work even when
    # LLM calls are disabled.
    bow_seed_values = skeleton.placeholder_map.get("bow_seed_values")
    if bow_seed_values and pending_bow_entries:
        for name in list(pending_bow_entries):
            seed_vals = bow_seed_values.get(name)
            if seed_vals and isinstance(seed_vals, list) and len(seed_vals) >= 3:
                factories[name] = FactorySpec(
                    placeholder_name=name,
                    tier=GenerationTier.BAG_OF_WORDS,
                    value_type=pending_bow_entries[name].value_type,
                    values=seed_vals,
                    model_used="llm_gen_seed",
                    generation_note="Pre-seeded from LLM skeleton BOW values",
                    provenance={
                        "factory_origin": "bow_seed",
                        "placeholder_origin": pending_bow_entries[name].provenance.get("strategy", pending_bow_entries[name].source),
                    },
                )
                del pending_bow_entries[name]

    # Determine which LLM phases have work
    has_bow = bool(pending_bow_entries) and client and not config.no_llm
    linked_groups = _build_linked_groups(skeleton_for_fill, assignments)

    # S4-C: Route singleton codegen groups (no inter-placeholder constraints) back
    # to HARDCODED — saves an LLM call per singleton without quality loss.
    singleton_demoted = []
    for group_name, group_entries in list(linked_groups.items()):
        if len(group_entries) == 1:
            solo_name = next(iter(group_entries))
            solo_entry = group_entries[solo_name]
            hardcoded = build_hardcoded_factory(solo_entry)
            if hardcoded:
                hardcoded.provenance.update({
                    "factory_origin": "hardcoded_demoted_from_codegen",
                    "placeholder_origin": solo_entry.provenance.get("strategy", solo_entry.source),
                })
                factories[solo_name] = hardcoded
                assignments[solo_name] = GenerationTier.HARDCODED
                del linked_groups[group_name]
                singleton_demoted.append(solo_name)
    if singleton_demoted:
        print(f"         singleton codegen demoted to hardcoded: {singleton_demoted}", flush=True)

    has_codegen = bool(linked_groups) and client and not config.no_llm

    if has_bow and has_codegen and config.llm_max_workers > 1:
        # Run BOW and CodeGen phases concurrently
        with ThreadPoolExecutor(max_workers=2) as phase_executor:
            bow_future = phase_executor.submit(
                _run_bow_phase,
                pending_bow_entries,
                config=config, client=client,
                prompt_files=prompt_files, prompt_shas=prompt_shas, cache=cache,
                corpus_name=skeleton.corpus_name,
                bow_seed_values=skeleton.placeholder_map.get("bow_seed_values"),
            )
            codegen_future = phase_executor.submit(
                _run_codegen_phase,
                linked_groups,
                skeleton=skeleton_for_fill, config=config, client=client,
                prompt_files=prompt_files, prompt_shas=prompt_shas, cache=cache,
            )
            bow_f, bow_u = bow_future.result()
            codegen_f, codegen_u = codegen_future.result()
        factories.update(bow_f)
        usage_records.extend(bow_u)
        factories.update(codegen_f)
        usage_records.extend(codegen_u)
    else:
        # Sequential path
        if has_bow:
            bow_f, bow_u = _run_bow_phase(
                pending_bow_entries,
                config=config, client=client,
                prompt_files=prompt_files, prompt_shas=prompt_shas, cache=cache,
                corpus_name=skeleton.corpus_name,
                bow_seed_values=skeleton.placeholder_map.get("bow_seed_values"),
            )
            factories.update(bow_f)
            usage_records.extend(bow_u)
        elif pending_bow_entries:
            for name, entry in pending_bow_entries.items():
                factories[name] = FactorySpec(
                    placeholder_name=name,
                    tier=GenerationTier.BAG_OF_WORDS,
                    value_type=entry.value_type,
                    values=[entry.canonical_value or name],
                    generation_note="Bag-of-words skipped",
                    fallback_used=True,
                    provenance={
                        "factory_origin": "bag_of_words_canonical_fallback",
                        "placeholder_origin": entry.provenance.get("strategy", entry.source),
                    },
                )

        if has_codegen:
            codegen_f, codegen_u = _run_codegen_phase(
                linked_groups,
                skeleton=skeleton_for_fill, config=config, client=client,
                prompt_files=prompt_files, prompt_shas=prompt_shas, cache=cache,
            )
            factories.update(codegen_f)
            usage_records.extend(codegen_u)
        elif linked_groups:
            for group_name, group_entries in linked_groups.items():
                for name, entry in group_entries.items():
                    factories[name] = FactorySpec(
                        placeholder_name=name,
                        tier=GenerationTier.CODE_GEN,
                        value_type=entry.value_type,
                        values=[entry.canonical_value or name],
                        linked_placeholders=list(group_entries.keys()),
                        linked_group_name=group_name,
                        model_used=config.codegen_model,
                        generation_note="Code-gen skipped",
                        fallback_used=True,
                        provenance={"factory_origin": "codegen_canonical_fallback"},
                    )

    if config.use_fallback_factories:
        for name in extract_placeholder_names(skeleton_for_fill.template_text):
            if name in factories:
                continue
            entry = skeleton_for_fill.all_placeholders.get(name)
            if entry is None:
                continue
            fallback_factory = build_fallback_factory(entry)
            fallback_factory.provenance.update({
                "factory_origin": "fallback_factory",
                "placeholder_origin": entry.provenance.get("strategy", entry.source),
            })
            factories[name] = fallback_factory

    samples = fill_template_batch(
        skeleton_for_fill,
        factories,
        n_samples=config.samples_per_skeleton,
        render_surface_forms=config.render_surface_forms,
        apply_ocr_noise_to_text=config.apply_ocr_noise,
        ocr_noise_level=config.ocr_noise_level,
        per_occurrence_variation=config.per_occurrence_variation,
        apply_layout_perturbation=config.apply_layout_perturbation,
        layout_perturbation_intensity=config.layout_perturbation_intensity,
        field_aware_ocr_noise=config.field_aware_ocr_noise,
    )

    valid_samples = [sample for sample in samples if not sample.meta.get("quarantined")]
    quarantined_samples = [sample for sample in samples if sample.meta.get("quarantined")]
    factory_metrics = _record_factory_metrics(factories)
    variation_metrics = _record_variation_metrics(skeleton_for_fill, samples)
    dataset_metrics = _record_dataset_metrics(skeleton_for_fill, samples)
    semantic_checks = run_semantic_checks(samples, skeleton_for_fill)
    usage_totals = _usage_totals(usage_records)

    return {
        "doc_id": skeleton.doc_id,
        "corpus_name": skeleton.corpus_name,
        "skeleton_source": skeleton.skeleton_source,
        "run_mode": _run_mode(config),
        "tier_assignments": tier_assignments,
        "factories": {name: factory.to_record() for name, factory in factories.items()},
        "factory_metrics": factory_metrics,
        "variation_metrics": variation_metrics,
        "dataset_metrics": dataset_metrics,
        "semantic_checks": semantic_checks,
        "llm_usage": usage_totals,
        "template_placeholder_count": len(template_coverage["template_placeholder_names"]),
        "template_missing_from_map": template_coverage["missing_from_map"],
        "synthesized_placeholder_names": template_coverage["synthesized_placeholders"],
        "total_samples": len(samples),
        "valid_samples": len(valid_samples),
        "quarantined_samples": len(quarantined_samples),
        "quarantine_reasons": Counter(
            sample.meta.get("quarantine_reason") or "unknown"
            for sample in quarantined_samples
        ),
        "samples": samples,
    }


def _write_doc_artifacts(run_dir: Path, result: Dict[str, Any]) -> None:
    doc_dir = _doc_dir(
        run_dir,
        result["corpus_name"],
        result["doc_id"],
        result["skeleton_source"],
    )
    doc_dir.mkdir(parents=True, exist_ok=True)
    _dump_json(doc_dir / "factories.json", result["factories"])
    _dump_json(doc_dir / "tier_assignments.json", result["tier_assignments"])

    valid_rows: List[Dict[str, Any]] = []
    for sample in result["samples"]:
        i = sample.sample_id
        _dump_text(doc_dir / f"sample_{i}_filled.md", sample.filled_text)
        _dump_json(doc_dir / f"sample_{i}_gt.json", sample.gt_json)
        _dump_json(doc_dir / f"sample_{i}_meta.json", sample.meta)
        if not sample.meta.get("quarantined"):
            valid_rows.append(sample.to_jsonl_record())

    if valid_rows:
        lines = [json.dumps(row, ensure_ascii=False) for row in valid_rows]
        _dump_text(doc_dir / "samples.jsonl", "\n".join(lines) + "\n")

    _dump_json(doc_dir / "result.json", _serialize_result(result))


def _load_existing_results(run_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
    results: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    if not run_dir.is_dir():
        return results
    for result_path in sorted(run_dir.glob("*/*/result.json")):
        result = _load_json(result_path)
        results[result["corpus_name"]].append(result)
    return dict(results)


def _collect_dataset_rows(run_dir: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for meta_path in sorted(run_dir.glob("*/*/sample_*_meta.json")):
        try:
            meta = _load_json(meta_path)
            if meta.get("quarantined"):
                continue
            stem = meta_path.stem.removesuffix("_meta")
            doc_dir = meta_path.parent
            filled_path = doc_dir / f"{stem}_filled.md"
            gt_path = doc_dir / f"{stem}_gt.json"
            if not filled_path.is_file() or not gt_path.is_file():
                continue
            filled = filled_path.read_text(encoding="utf-8")
            gt = _load_json(gt_path)
            corpus_name = doc_dir.parent.name
            result_path = doc_dir / "result.json"
            if result_path.is_file():
                result = _load_json(result_path)
                skeleton_source = str(result.get("skeleton_source", "block2"))
                template_name = str(result.get("doc_id", doc_dir.name))
            else:
                skeleton_source = "block2"
                template_name = doc_dir.name
            sample_id = int(stem.split("_")[-1])
            rows.append(
                {
                    "input": filled,
                    "output": json.dumps(gt, ensure_ascii=False),
                    "_meta": {
                        "template": f"{corpus_name}/{template_name}",
                        "skeleton_source": skeleton_source,
                        "sample_id": sample_id,
                    },
                }
            )
        except (json.JSONDecodeError, ValueError, OSError):
            continue
    return rows


def _corpus_summary(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    total_samples = sum(result.get("total_samples", 0) for result in results)
    total_valid = sum(result.get("valid_samples", 0) for result in results)
    total_quarantined = sum(result.get("quarantined_samples", 0) for result in results)
    total_factories = sum(
        result.get("factory_metrics", {}).get("total_factories", 0) for result in results
    )
    total_fallbacks = sum(
        len(result.get("factory_metrics", {}).get("fallback_placeholders", []))
        for result in results
    )
    total_variable_placeholders = sum(
        result.get("variation_metrics", {}).get("variable_placeholders", 0)
        for result in results
    )
    total_changed_placeholders = sum(
        result.get("variation_metrics", {}).get("non_canonical_variable_placeholders", 0)
        for result in results
    )
    llm_models: Dict[str, Dict[str, float]] = defaultdict(
        lambda: {
            "call_count": 0,
            "attempt_count": 0,
            "elapsed_s": 0.0,
            "prompt_chars": 0,
            "response_chars": 0,
        }
    )
    quarantine_reasons: Counter[str] = Counter()
    for result in results:
        quarantine_reasons.update(result.get("quarantine_reasons", {}))
        for model, stats in result.get("llm_usage", {}).get("models", {}).items():
            llm_models[model]["call_count"] += int(stats.get("call_count", 0))
            llm_models[model]["attempt_count"] += int(stats.get("attempt_count", 0))
            llm_models[model]["elapsed_s"] += float(stats.get("elapsed_s", 0.0))
            llm_models[model]["prompt_chars"] += int(stats.get("prompt_chars", 0))
            llm_models[model]["response_chars"] += int(stats.get("response_chars", 0))

    # Aggregate dataset-grade metrics
    total_unique_inputs = sum(
        result.get("dataset_metrics", {}).get("unique_input_count", 0) for result in results
    )
    total_unique_outputs = sum(
        result.get("dataset_metrics", {}).get("unique_output_count", 0) for result in results
    )
    all_entropies: List[float] = []
    all_avg_uniques: List[float] = []
    for result in results:
        dm = result.get("dataset_metrics", {})
        for v in dm.get("per_placeholder_entropy", {}).values():
            all_entropies.append(v)
        avg_u = dm.get("avg_unique_values_per_placeholder", 0.0)
        if avg_u > 0:
            all_avg_uniques.append(avg_u)

    return {
        "docs_processed": len(results),
        "total_samples": total_samples,
        "total_valid": total_valid,
        "total_quarantined": total_quarantined,
        "valid_sample_rate_pct": round(total_valid / total_samples * 100, 1) if total_samples else 0.0,
        "total_factories": total_factories,
        "total_fallback_factories": total_fallbacks,
        "fallback_rate_pct": round(total_fallbacks / total_factories * 100, 1) if total_factories else 0.0,
        "variable_placeholders": total_variable_placeholders,
        "non_canonical_variable_placeholders": total_changed_placeholders,
        "non_canonical_variation_rate_pct": round(
            total_changed_placeholders / total_variable_placeholders * 100, 1
        ) if total_variable_placeholders else 0.0,
        "unique_input_count": total_unique_inputs,
        "unique_output_count": total_unique_outputs,
        "duplicate_input_rate_pct": round(
            (total_valid - total_unique_inputs) / total_valid * 100, 1
        ) if total_valid else 0.0,
        "duplicate_output_rate_pct": round(
            (total_valid - total_unique_outputs) / total_valid * 100, 1
        ) if total_valid else 0.0,
        "avg_placeholder_entropy": round(
            sum(all_entropies) / len(all_entropies), 4
        ) if all_entropies else 0.0,
        "avg_unique_values_per_placeholder": round(
            sum(all_avg_uniques) / len(all_avg_uniques), 2
        ) if all_avg_uniques else 0.0,
        "quarantine_reasons": dict(quarantine_reasons),
        "llm_usage": {
            model: {
                **stats,
                "elapsed_s": round(stats["elapsed_s"], 3),
            }
            for model, stats in llm_models.items()
        },
    }


def run_block3(config: Block3Config) -> Dict[str, Any]:
    random.seed(config.seed)

    prompts_dir = Path(__file__).parent / "prompts"
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if config.resume_run_dir:
        run_dir = Path(config.resume_run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        run_id = run_dir.name
    else:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = output_dir / f"block3_{timestamp}"
        run_dir.mkdir(parents=True, exist_ok=True)
        run_id = run_dir.name

    prompt_files = _prompt_files(prompts_dir, config)
    prompt_versions = collect_prompt_versions(prompt_files)

    client: Optional[LLMClient] = None
    if not config.no_llm:
        client = LLMClient()

    cache: Optional[FactoryCache] = None
    if config.cache_enabled:
        cache = FactoryCache(output_dir / "cache")

    skeletons_by_corpus: Dict[str, List[SkeletonRecord]] = {}
    if config.block2_run_dir:
        skeletons_by_corpus = load_block2_skeletons(
            Path(config.block2_run_dir),
            corpora=config.corpora,
            max_docs_per_corpus=config.max_docs_per_corpus,
        )

    all_results = _load_existing_results(run_dir) if config.resume_run_dir else {}

    for corpus_name, skeletons in skeletons_by_corpus.items():
        total_skeletons = len(skeletons)
        print(f"\nCorpus: {corpus_name}  ({total_skeletons} skeletons)", flush=True)
        corpus_results = all_results.setdefault(corpus_name, [])
        completed_keys = {
            _doc_key(result["corpus_name"], result["doc_id"], result["skeleton_source"])
            for result in corpus_results
        }
        # Filter to pending skeletons
        pending: List[Tuple[int, SkeletonRecord]] = []
        for skeleton_idx, skeleton in enumerate(skeletons, 1):
            key = _doc_key(skeleton.corpus_name, skeleton.doc_id, skeleton.skeleton_source)
            if key in completed_keys:
                print(f"  [{skeleton_idx}/{total_skeletons}] {skeleton.doc_id}  (resumed, skipping)", flush=True)
            else:
                pending.append((skeleton_idx, skeleton))

        def _process_one_skeleton(idx: int, skel: SkeletonRecord) -> Dict[str, Any]:
            print(f"  [{idx}/{total_skeletons}] {skel.doc_id}", flush=True)
            result = process_skeleton(
                skel,
                config=config,
                client=client,
                prompt_files=prompt_files,
                cache=cache,
            )
            fm = result["factory_metrics"]
            print(
                f"  [{idx}/{total_skeletons}] {skel.doc_id} — "
                f"valid={result['valid_samples']}/{result['total_samples']}"
                f"  quarantined={result['quarantined_samples']}"
                f"  factories={fm['total_factories']}"
                f"  fallbacks={len(fm['fallback_placeholders'])}",
                flush=True,
            )
            _write_doc_artifacts(run_dir, result)
            return result

        effective_workers = min(config.llm_max_workers, len(pending)) if config.llm_max_workers > 1 else 1

        if effective_workers <= 1:
            for idx, skel in pending:
                result = _process_one_skeleton(idx, skel)
                serialized = _serialize_result(result)
                corpus_results.append(serialized)
                completed_keys.add(_doc_key(skel.corpus_name, skel.doc_id, skel.skeleton_source))
                _write_run_state(run_dir, all_results)
        else:
            with ThreadPoolExecutor(max_workers=effective_workers) as executor:
                future_to_idx = {
                    executor.submit(_process_one_skeleton, idx, skel): (idx, skel)
                    for idx, skel in pending
                }
                finished: List[Tuple[int, SkeletonRecord, Dict[str, Any]]] = []
                for future in as_completed(future_to_idx):
                    idx, skel = future_to_idx[future]
                    finished.append((idx, skel, future.result()))
            # Merge results in doc order
            finished.sort(key=lambda x: x[0])
            for idx, skel, result in finished:
                serialized = _serialize_result(result)
                corpus_results.append(serialized)
                completed_keys.add(_doc_key(skel.corpus_name, skel.doc_id, skel.skeleton_source))
            _write_run_state(run_dir, all_results)

    for corpus_name in list(all_results):
        all_results[corpus_name] = sorted(
            all_results[corpus_name],
            key=lambda item: (item["doc_id"], item["skeleton_source"]),
        )

    all_dataset_rows = _collect_dataset_rows(run_dir)
    if all_dataset_rows:
        lines = [json.dumps(row, ensure_ascii=False) for row in all_dataset_rows]
        _dump_text(run_dir / "dataset.jsonl", "\n".join(lines) + "\n")

    corpus_summaries = {
        corpus_name: _corpus_summary(results)
        for corpus_name, results in all_results.items()
    }

    total_valid = sum(summary["total_valid"] for summary in corpus_summaries.values())
    total_quarantined = sum(summary["total_quarantined"] for summary in corpus_summaries.values())
    summary = {
        "run_id": run_id,
        "run_mode": _run_mode(config),
        "total_skeletons": sum(len(results) for results in all_results.values()),
        "total_samples": total_valid + total_quarantined,
        "total_valid": total_valid,
        "total_quarantined": total_quarantined,
        "dataset_rows": len(all_dataset_rows),
        "corpus_summaries": corpus_summaries,
    }

    manifest = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "timestamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "config": _config_to_manifest(config),
        "prompt_versions": [version.to_record() for version in prompt_versions],
    }

    _dump_json(run_dir / "run_manifest.json", manifest)
    _dump_json(run_dir / "summary.json", summary)
    _write_run_state(run_dir, all_results)

    return {
        "manifest": manifest,
        "summary": summary,
        "results": all_results,
        "run_dir": str(run_dir),
    }
