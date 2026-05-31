from __future__ import annotations

import json
import random
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from auto_augment.block3.step_pipeline.contracts import (
    Block3Config,
    FactorySpec,
    FilledSample,
    GenerationTier,
    PlaceholderEntry,
    ProjectPaths,
)
from auto_augment.block3.step_pipeline.llm_clients import LightningChatClient
from auto_augment.block3.step_pipeline.prompting import (
    collect_prompt_versions,
    prompt_version_map,
)
from auto_augment.block3.step_pipeline.step01_io import (
    build_project_paths,
    dump_json,
    dump_text,
    ensure_dirs,
    find_project_root,
    load_block1_skeletons,
    load_block2_skeletons,
    make_run_id,
)
from auto_augment.block3.step_pipeline.step02_triage import (
    extract_placeholder_refs,
    is_codegen_rule_text,
    triage_skeleton,
)
from auto_augment.block3.step_pipeline.step03_hardcoded_factories import (
    build_hardcoded_factory,
)
from auto_augment.block3.step_pipeline.step04_bag_of_words import (
    generate_bag_of_words_batch,
)
from auto_augment.block3.step_pipeline.step05_code_gen import (
    generate_code_factories_batch,
)
from auto_augment.block3.step_pipeline.step06_factory_cache import (
    CacheContext,
    FactoryCache,
)
from auto_augment.block3.step_pipeline.step07_filler import fill_template_batch
from auto_augment.block3.step_pipeline.step07_validation import (
    sanitize_known_placeholder_residue,
    validate_text_quality,
)


def _prompt_file_map(paths: ProjectPaths) -> Dict[str, Path]:
    return {
        "step01_triage": paths.prompts_dir / "step01_triage" / "v1_triage_prompt.txt",
        "step02_bag_of_words": paths.prompts_dir
        / "step02_bag_of_words"
        / "v1_bag_of_words_prompt.txt",
        "step03_code_gen": paths.prompts_dir
        / "step03_code_gen"
        / "v1_code_gen_prompt.txt",
    }


def _request_details(
    *,
    tier: GenerationTier,
    config: Block3Config,
    prompt_versions: Dict[str, str],
) -> tuple[str, str]:
    if tier == GenerationTier.PASSTHROUGH:
        return "passthrough", "none"
    if tier == GenerationTier.HARDCODED:
        return "hardcoded", "none"
    if tier == GenerationTier.BAG_OF_WORDS:
        requested_model = "no_llm" if config.no_llm else config.bow_model
        return requested_model, prompt_versions.get("step02_bag_of_words", "none")
    if tier == GenerationTier.CODE_GEN:
        requested_model = "no_llm" if config.no_llm else config.codegen_model
        return requested_model, prompt_versions.get("step03_code_gen", "none")
    return "none", "none"


def _build_cache_context(
    *,
    tier: GenerationTier,
    group_signature: str,
    config: Block3Config,
    prompt_versions: Dict[str, str],
) -> CacheContext:
    requested_model, prompt_version = _request_details(
        tier=tier,
        config=config,
        prompt_versions=prompt_versions,
    )
    return CacheContext(
        requested_model=requested_model,
        no_llm=config.no_llm,
        generation_tier=tier.value,
        group_signature=group_signature,
        prompt_version=prompt_version,
        sandbox_policy=config.sandbox_policy,
    )


def _build_passthrough_factory(entry: PlaceholderEntry) -> FactorySpec:
    value = entry.canonical_value
    if value is None and entry.surface_examples:
        value = entry.surface_examples[0]
    if value is None:
        value = entry.name
    return FactorySpec(
        placeholder_name=entry.name,
        tier=GenerationTier.PASSTHROUGH,
        value_type=entry.value_type,
        values=[value],
        generation_note="Canonical passthrough factory",
    )


def _annotate_factory(
    factory: FactorySpec,
    *,
    tier: GenerationTier,
    config: Block3Config,
    prompt_versions: Dict[str, str],
    linked_group_name: str,
    linked_placeholders: Sequence[str],
    rules: Sequence[str],
    cache_key: Optional[str],
    cache_status: str,
    source: str,
) -> FactorySpec:
    requested_model, prompt_version = _request_details(
        tier=tier,
        config=config,
        prompt_versions=prompt_versions,
    )
    provenance = dict(factory.provenance)
    provenance.update(
        {
            "source": source,
            "requested_model": requested_model,
            "prompt_version": prompt_version,
            "linked_group_name": linked_group_name,
            "linked_placeholders": list(linked_placeholders),
            "rules": list(rules),
            "sandbox_policy": config.sandbox_policy,
        }
    )
    provenance["cache"] = {
        "status": cache_status,
        "key": cache_key,
        "enabled": config.cache_enabled,
    }
    factory.linked_group_name = linked_group_name
    if linked_placeholders:
        factory.linked_placeholders = list(linked_placeholders)
    factory.provenance = provenance
    return factory


def _build_codegen_groups(
    all_entries: Dict[str, PlaceholderEntry],
    tier_assignments: Dict[str, GenerationTier],
    global_rules: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    codegen_names = sorted(
        name for name, tier in tier_assignments.items() if tier == GenerationTier.CODE_GEN
    )
    if not codegen_names:
        return {}

    adjacency = {name: set() for name in codegen_names}
    group_rule_records: list[tuple[str, set[str]]] = []
    all_names = list(all_entries.keys())

    def register_rule(rule: str, origin_name: Optional[str] = None) -> None:
        if not is_codegen_rule_text(rule):
            return
        referenced = set(extract_placeholder_refs(rule, all_names))
        if origin_name and origin_name in adjacency:
            referenced.add(origin_name)
        referenced &= set(codegen_names)
        if origin_name in adjacency and not referenced:
            referenced = {origin_name}
        if not referenced:
            return
        if len(referenced) > 1:
            refs_list = sorted(referenced)
            for idx, left in enumerate(refs_list):
                for right in refs_list[idx + 1 :]:
                    adjacency[left].add(right)
                    adjacency[right].add(left)
        group_rule_records.append((rule, referenced))

    for entry in all_entries.values():
        for rule in entry.rules:
            register_rule(rule, origin_name=entry.name)
    for rule in global_rules:
        register_rule(rule)

    groups: Dict[str, Dict[str, Any]] = {}
    seen: set[str] = set()
    for start in codegen_names:
        if start in seen:
            continue
        stack = [start]
        component: set[str] = set()
        while stack:
            current = stack.pop()
            if current in component:
                continue
            component.add(current)
            stack.extend(sorted(adjacency[current] - component))
        seen.update(component)
        component_names = sorted(component)
        group_name = "__".join(component_names)
        component_rules = [
            rule
            for rule, refs in group_rule_records
            if refs & component
        ]
        groups[group_name] = {
            "entries": {name: all_entries[name] for name in component_names},
            "rules": sorted(dict.fromkeys(component_rules)),
        }
    return groups


def process_skeleton(
    skeleton,
    *,
    config: Block3Config,
    client: Optional[LightningChatClient],
    prompt_files: Dict[str, Path],
    prompt_versions: Dict[str, str],
    cache: FactoryCache,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Process one skeleton: triage -> factories -> fill -> samples."""
    doc_started = time.perf_counter()
    sanitized_template_text, prefill_sanitation = sanitize_known_placeholder_residue(
        skeleton.template_text
    )
    prefill_validation = validate_text_quality(
        sanitized_template_text,
        allow_placeholders=True,
    )
    skeleton_for_fill = replace(
        skeleton,
        template_text=sanitized_template_text,
    )
    tier_assignments = triage_skeleton(skeleton)

    if verbose:
        tier_counts: Dict[str, int] = {}
        for tier in tier_assignments.values():
            tier_counts[tier.value] = tier_counts.get(tier.value, 0) + 1
        print(f"  [triage] {skeleton.doc_id} tiers: {tier_counts}", flush=True)

    factories: Dict[str, FactorySpec] = {}
    all_entries = skeleton.all_placeholders

    for name, tier in tier_assignments.items():
        if tier != GenerationTier.PASSTHROUGH:
            continue
        entry = all_entries.get(name)
        if entry is None:
            continue
        factories[name] = _annotate_factory(
            _build_passthrough_factory(entry),
            tier=tier,
            config=config,
            prompt_versions=prompt_versions,
            linked_group_name=name,
            linked_placeholders=[name],
            rules=entry.rules,
            cache_key=None,
            cache_status="disabled",
            source="passthrough",
        )

    for name, tier in tier_assignments.items():
        if tier != GenerationTier.HARDCODED:
            continue
        entry = all_entries.get(name)
        if entry is None:
            continue

        context = _build_cache_context(
            tier=tier,
            group_signature=name,
            config=config,
            prompt_versions=prompt_versions,
        )
        cached = cache.get(name, entry.value_type, entry.rules, entry.description, context)
        if cached:
            factories[name] = cached
            continue

        factory = build_hardcoded_factory(entry)
        if factory:
            factory = _annotate_factory(
                factory,
                tier=tier,
                config=config,
                prompt_versions=prompt_versions,
                linked_group_name=name,
                linked_placeholders=[name],
                rules=entry.rules,
                cache_key=None,
                cache_status="pending_store" if config.cache_enabled else "disabled",
                source="hardcoded",
            )
            cache_key = cache.put(
                factory,
                value_type=entry.value_type,
                rules=entry.rules,
                description=entry.description,
                context=context,
            )
            factories[name] = _annotate_factory(
                factory,
                tier=tier,
                config=config,
                prompt_versions=prompt_versions,
                linked_group_name=name,
                linked_placeholders=[name],
                rules=entry.rules,
                cache_key=cache_key,
                cache_status="stored" if config.cache_enabled else "disabled",
                source="hardcoded",
            )
            if config.cache_enabled:
                cache.put(
                    factories[name],
                    value_type=entry.value_type,
                    rules=entry.rules,
                    description=entry.description,
                    context=context,
                )
        else:
            tier_assignments[name] = GenerationTier.BAG_OF_WORDS

    bow_entries: Dict[str, PlaceholderEntry] = {}
    bow_contexts: Dict[str, CacheContext] = {}
    for name, tier in tier_assignments.items():
        if tier != GenerationTier.BAG_OF_WORDS or name in factories:
            continue
        entry = all_entries.get(name)
        if entry is None:
            continue
        context = _build_cache_context(
            tier=tier,
            group_signature=name,
            config=config,
            prompt_versions=prompt_versions,
        )
        cached = cache.get(name, entry.value_type, entry.rules, entry.description, context)
        if cached:
            factories[name] = cached
            continue
        bow_entries[name] = entry
        bow_contexts[name] = context

    if bow_entries and client and not config.no_llm:
        bow_factories, _bow_metas = generate_bag_of_words_batch(
            bow_entries,
            client=client,
            model=config.bow_model,
            prompt_path=prompt_files["step02_bag_of_words"],
            verbose=verbose,
        )
        for name, factory in bow_factories.items():
            entry = bow_entries[name]
            factory = _annotate_factory(
                factory,
                tier=GenerationTier.BAG_OF_WORDS,
                config=config,
                prompt_versions=prompt_versions,
                linked_group_name=name,
                linked_placeholders=[name],
                rules=entry.rules,
                cache_key=None,
                cache_status="pending_store" if config.cache_enabled else "disabled",
                source="llm_bag_of_words",
            )
            cache_key = cache.put(
                factory,
                value_type=entry.value_type,
                rules=entry.rules,
                description=entry.description,
                context=bow_contexts[name],
            )
            factories[name] = _annotate_factory(
                factory,
                tier=GenerationTier.BAG_OF_WORDS,
                config=config,
                prompt_versions=prompt_versions,
                linked_group_name=name,
                linked_placeholders=[name],
                rules=entry.rules,
                cache_key=cache_key,
                cache_status="stored" if config.cache_enabled else "disabled",
                source="llm_bag_of_words",
            )
            if config.cache_enabled:
                cache.put(
                    factories[name],
                    value_type=entry.value_type,
                    rules=entry.rules,
                    description=entry.description,
                    context=bow_contexts[name],
                )
    elif bow_entries:
        for name, entry in bow_entries.items():
            factory = FactorySpec(
                placeholder_name=name,
                tier=GenerationTier.BAG_OF_WORDS,
                value_type=entry.value_type,
                values=[entry.canonical_value] if entry.canonical_value else [name],
                generation_note="No-LLM fallback (canonical value only)",
                fallback_used=True,
            )
            factories[name] = _annotate_factory(
                factory,
                tier=GenerationTier.BAG_OF_WORDS,
                config=config,
                prompt_versions=prompt_versions,
                linked_group_name=name,
                linked_placeholders=[name],
                rules=entry.rules,
                cache_key=None,
                cache_status="disabled",
                source="no_llm_fallback",
            )

    codegen_groups = _build_codegen_groups(
        all_entries,
        tier_assignments,
        skeleton.global_rules,
    )
    codegen_group_contexts: Dict[str, CacheContext] = {}
    pending_codegen_groups: Dict[str, Dict[str, Any]] = {}

    for group_name, group_data in codegen_groups.items():
        entries = group_data["entries"]
        group_rules = group_data["rules"]
        primary_entry = entries[next(iter(entries))]
        context = _build_cache_context(
            tier=GenerationTier.CODE_GEN,
            group_signature=group_name,
            config=config,
            prompt_versions=prompt_versions,
        )
        cached = cache.get(
            group_name,
            primary_entry.value_type,
            group_rules,
            " | ".join(entry.description for entry in entries.values()),
            context,
        )
        if cached:
            factories[group_name] = cached
            continue
        pending_codegen_groups[group_name] = group_data
        codegen_group_contexts[group_name] = context

    if pending_codegen_groups and client and not config.no_llm:
        code_factories, _code_metas = generate_code_factories_batch(
            pending_codegen_groups,
            client=client,
            model=config.codegen_model,
            prompt_path=prompt_files["step03_code_gen"],
            sandbox_policy=config.sandbox_policy,
            sandbox_timeout_s=config.sandbox_timeout_s,
            max_retries=config.sandbox_max_retries,
            verbose=verbose,
        )
        for group_name, factory in code_factories.items():
            group_data = pending_codegen_groups[group_name]
            entries = group_data["entries"]
            group_rules = group_data["rules"]
            primary_entry = entries[next(iter(entries))]
            factory = _annotate_factory(
                factory,
                tier=GenerationTier.CODE_GEN,
                config=config,
                prompt_versions=prompt_versions,
                linked_group_name=group_name,
                linked_placeholders=list(entries.keys()),
                rules=group_rules,
                cache_key=None,
                cache_status="pending_store" if config.cache_enabled else "disabled",
                source="llm_code_gen",
            )
            cache_key = cache.put(
                factory,
                value_type=primary_entry.value_type,
                rules=group_rules,
                description=" | ".join(entry.description for entry in entries.values()),
                context=codegen_group_contexts[group_name],
            )
            factories[group_name] = _annotate_factory(
                factory,
                tier=GenerationTier.CODE_GEN,
                config=config,
                prompt_versions=prompt_versions,
                linked_group_name=group_name,
                linked_placeholders=list(entries.keys()),
                rules=group_rules,
                cache_key=cache_key,
                cache_status="stored" if config.cache_enabled else "disabled",
                source="llm_code_gen",
            )
            if config.cache_enabled:
                cache.put(
                    factories[group_name],
                    value_type=primary_entry.value_type,
                    rules=group_rules,
                    description=" | ".join(entry.description for entry in entries.values()),
                    context=codegen_group_contexts[group_name],
                )
    elif pending_codegen_groups:
        for group_name, group_data in pending_codegen_groups.items():
            entries = group_data["entries"]
            values = [
                {
                    name: (
                        str(entry.canonical_value)
                        if entry.canonical_value is not None
                        else name
                    )
                    for name, entry in entries.items()
                }
            ]
            factory = FactorySpec(
                placeholder_name=next(iter(entries)),
                tier=GenerationTier.CODE_GEN,
                value_type=entries[next(iter(entries))].value_type,
                values=values,
                linked_placeholders=list(entries.keys()),
                linked_group_name=group_name,
                generation_note="No-LLM fallback (canonical value only)",
                fallback_used=True,
            )
            factories[group_name] = _annotate_factory(
                factory,
                tier=GenerationTier.CODE_GEN,
                config=config,
                prompt_versions=prompt_versions,
                linked_group_name=group_name,
                linked_placeholders=list(entries.keys()),
                rules=group_data["rules"],
                cache_key=None,
                cache_status="disabled",
                source="no_llm_fallback",
            )

    samples = fill_template_batch(
        skeleton_for_fill,
        factories,
        n_samples=config.samples_per_skeleton,
    )

    sample_records: List[Dict[str, Any]] = []
    quarantined_samples_count = 0
    emitted_samples_count = 0
    prefill_issue = not prefill_validation["valid"]
    prefill_warnings = list(prefill_validation["text_quality_warnings"])

    for sample in samples:
        render_validation = validate_text_quality(
            sample.filled_text,
            allow_placeholders=False,
        )
        warnings = sorted(
            set(
                prefill_warnings
                + list(render_validation["text_quality_warnings"])
                + (["prefill_template_invalid"] if prefill_issue else [])
            )
        )
        quarantined = prefill_issue or not render_validation["valid"]
        quarantine_reason = ""
        if quarantined:
            if prefill_issue:
                quarantine_reason = "prefill_template_invalid"
            elif render_validation["leftover_placeholder_count"] > 0:
                quarantine_reason = "leftover_placeholders"
            else:
                quarantine_reason = "brace_residue"
            quarantined_samples_count += 1
        else:
            emitted_samples_count += 1

        sample.meta.update(
            {
                "brace_residue_count": (
                    prefill_validation["brace_residue_count"]
                    + render_validation["brace_residue_count"]
                ),
                "leftover_placeholder_count": render_validation[
                    "leftover_placeholder_count"
                ],
                "text_quality_warnings": warnings,
                "render_validation": render_validation,
                "prefill_template_valid": prefill_validation["valid"],
                "prefill_repair_count": prefill_sanitation["repair_count"],
                "quarantined": quarantined,
                "quarantine_reason": quarantine_reason,
            }
        )
        sample_records.append(
            {
                "sample_id": sample.sample_id,
                "quarantined": quarantined,
                "quarantine_reason": quarantine_reason,
                "brace_residue_count": sample.meta["brace_residue_count"],
                "leftover_placeholder_count": sample.meta[
                    "leftover_placeholder_count"
                ],
                "text_quality_warnings": warnings,
                "render_validation": render_validation,
            }
        )

    elapsed = time.perf_counter() - doc_started
    if verbose:
        print(
            f"  [fill] {skeleton.doc_id} -> {len(samples)} samples "
            f"({elapsed:.1f}s, {len(factories)} factories)",
            flush=True,
        )

    return {
        "doc_id": skeleton.doc_id,
        "corpus_name": skeleton.corpus_name,
        "skeleton_source": skeleton.skeleton_source,
        "tier_assignments": {k: v.value for k, v in tier_assignments.items()},
        "factories": {k: v.to_record() for k, v in factories.items()},
        "factories_count": len(factories),
        "samples_generated_count": len(samples),
        "samples_count": emitted_samples_count,
        "samples_quarantined_count": quarantined_samples_count,
        "prefill_sanitation": prefill_sanitation,
        "prefill_validation": prefill_validation,
        "sample_records": sample_records,
        "samples": samples,
        "elapsed_s": round(elapsed, 2),
    }


def process_corpus(
    skeletons,
    *,
    config: Block3Config,
    client: Optional[LightningChatClient],
    prompt_files: Dict[str, Path],
    prompt_versions: Dict[str, str],
    cache: FactoryCache,
    run_dir: Path,
) -> List[Dict[str, Any]]:
    """Process all skeletons in a corpus."""
    results: List[Dict[str, Any]] = []
    total = len(skeletons)

    if config.verbose and total:
        corpus_name = skeletons[0].corpus_name
        print(f"[block3] corpus={corpus_name} skeletons={total} started", flush=True)

    for index, skeleton in enumerate(skeletons, start=1):
        if config.verbose:
            print(
                f"[block3] {skeleton.corpus_name} {index}/{total} "
                f"doc={skeleton.doc_id} source={skeleton.skeleton_source}",
                flush=True,
            )

        result = process_skeleton(
            skeleton,
            config=config,
            client=client,
            prompt_files=prompt_files,
            prompt_versions=prompt_versions,
            cache=cache,
            verbose=config.verbose,
        )

        if config.write_artifacts:
            doc_dir = (
                run_dir
                / skeleton.corpus_name
                / f"{skeleton.doc_id}_{skeleton.skeleton_source}"
            )
            ensure_dirs([doc_dir])
            dump_json(doc_dir / "factories.json", result["factories"])

            samples: List[FilledSample] = result["samples"]
            jsonl_lines = [
                json.dumps(sample.to_jsonl_record(), ensure_ascii=False)
                for sample in samples
                if not sample.meta.get("quarantined")
            ]
            dump_text(
                doc_dir / "samples.jsonl",
                ("\n".join(jsonl_lines) + "\n") if jsonl_lines else "",
            )

            for sample in samples:
                dump_text(
                    doc_dir / f"sample_{sample.sample_id}_filled.md",
                    sample.filled_text,
                )
                dump_json(
                    doc_dir / f"sample_{sample.sample_id}_gt.json",
                    sample.gt_json,
                )
                dump_json(
                    doc_dir / f"sample_{sample.sample_id}_meta.json",
                    sample.meta,
                )

            dump_json(doc_dir / "tier_assignments.json", result["tier_assignments"])
            dump_json(
                doc_dir / "result.json",
                {k: v for k, v in result.items() if k != "samples"},
            )

        results.append(result)

    return results


def run_block3(config: Block3Config) -> Dict[str, Any]:
    """Run the full Block 3 pipeline."""
    random.seed(config.seed)
    run_started = time.perf_counter()

    project_root = find_project_root()
    paths = build_project_paths(project_root)
    ensure_dirs([paths.artifact_dir, paths.runs_dir, paths.cache_dir])

    block2_skeletons = load_block2_skeletons(
        project_root,
        block2_run_dir=config.block2_run_dir,
        corpora=config.corpora,
        max_docs_per_corpus=config.max_docs_per_corpus,
    )

    block1_skeletons: Dict[str, List[Any]] = {}
    if config.include_block1_skeletons:
        block1_skeletons = load_block1_skeletons(
            project_root,
            block1_run_dir=config.block1_run_dir,
            corpora=config.corpora,
            max_docs_per_corpus=config.max_docs_per_corpus,
        )

    all_skeletons: Dict[str, List[Any]] = {}
    for corpus, skels in block2_skeletons.items():
        all_skeletons.setdefault(corpus, []).extend(skels)
    for corpus, skels in block1_skeletons.items():
        all_skeletons.setdefault(corpus, []).extend(skels)

    if config.verbose:
        skeleton_counts = {k: len(v) for k, v in all_skeletons.items()}
        print(
            f"[block3] loaded skeletons: {skeleton_counts} "
            f"(block2={sum(len(v) for v in block2_skeletons.values())}, "
            f"block1={sum(len(v) for v in block1_skeletons.values())})",
            flush=True,
        )

    run_id = make_run_id()
    run_dir = paths.runs_dir / run_id
    ensure_dirs([run_dir])

    prompt_files = _prompt_file_map(paths)
    prompt_versions_list = collect_prompt_versions(prompt_files)
    prompt_versions = prompt_version_map(prompt_files)

    cache = FactoryCache(paths.cache_dir, enabled=config.cache_enabled)
    client: Optional[LightningChatClient] = None
    if not config.no_llm:
        client = LightningChatClient()

    all_results: List[Dict[str, Any]] = []
    corpus_summaries: Dict[str, Dict[str, Any]] = {}

    for corpus_name, skeletons in all_skeletons.items():
        results = process_corpus(
            skeletons,
            config=config,
            client=client,
            prompt_files=prompt_files,
            prompt_versions=prompt_versions,
            cache=cache,
            run_dir=run_dir,
        )
        all_results.extend(results)

        total_samples_generated = sum(r["samples_generated_count"] for r in results)
        total_samples = sum(r["samples_count"] for r in results)
        total_quarantined = sum(r["samples_quarantined_count"] for r in results)
        total_factories = sum(r["factories_count"] for r in results)
        corpus_summaries[corpus_name] = {
            "skeletons_processed": len(results),
            "total_samples_generated": total_samples_generated,
            "total_samples_emitted": total_samples,
            "total_samples_quarantined": total_quarantined,
            "total_factories_built": total_factories,
            "avg_samples_per_skeleton": (
                round(total_samples / len(results), 1) if results else 0
            ),
        }

    if config.write_artifacts:
        all_jsonl_lines = []
        for result in all_results:
            for sample in result["samples"]:
                if sample.meta.get("quarantined"):
                    continue
                all_jsonl_lines.append(
                    json.dumps(sample.to_jsonl_record(), ensure_ascii=False)
                )
        dump_text(run_dir / "dataset.jsonl", "\n".join(all_jsonl_lines) + "\n")

        manifest = {
            "run_id": run_id,
            "config": {
                "corpora": list(config.corpora),
                "block2_run_dir": config.block2_run_dir,
                "block1_run_dir": config.block1_run_dir,
                "include_block1_skeletons": config.include_block1_skeletons,
                "samples_per_skeleton": config.samples_per_skeleton,
                "max_docs_per_corpus": config.max_docs_per_corpus,
                "router_model": config.router_model,
                "bow_model": config.bow_model,
                "codegen_model": config.codegen_model,
                "sandbox_policy": config.sandbox_policy,
                "seed": config.seed,
                "no_llm": config.no_llm,
            },
            "model_routes": {
                "triage": config.router_model,
                "bag_of_words": config.bow_model,
                "code_gen": config.codegen_model,
            },
            "prompt_versions": [v.to_record() for v in prompt_versions_list],
            "skeleton_counts": {k: len(v) for k, v in all_skeletons.items()},
        }
        dump_json(run_dir / "run_manifest.json", manifest)

        summary = {
            "run_id": run_id,
            "total_skeletons": sum(len(v) for v in all_skeletons.values()),
            "total_samples": sum(r["samples_count"] for r in all_results),
            "total_samples_generated": sum(
                r["samples_generated_count"] for r in all_results
            ),
            "total_samples_quarantined": sum(
                r["samples_quarantined_count"] for r in all_results
            ),
            "corpus_summaries": corpus_summaries,
        }
        dump_json(run_dir / "summary.json", summary)

    elapsed = time.perf_counter() - run_started
    if config.verbose:
        total_samples = sum(r["samples_count"] for r in all_results)
        print(
            f"[block3] run complete run_id={run_id} "
            f"skeletons={len(all_results)} "
            f"total_samples={total_samples} "
            f"elapsed_s={elapsed:.1f}",
            flush=True,
        )

    return {
        "project_root": str(project_root),
        "run_dir": str(run_dir),
        "run_id": run_id,
        "summary": {
            "run_id": run_id,
            "total_skeletons": len(all_results),
            "total_samples": sum(r["samples_count"] for r in all_results),
            "total_samples_generated": sum(
                r["samples_generated_count"] for r in all_results
            ),
            "total_samples_quarantined": sum(
                r["samples_quarantined_count"] for r in all_results
            ),
            "corpus_summaries": corpus_summaries,
            "elapsed_s": round(elapsed, 2),
        },
        "results": all_results,
    }
