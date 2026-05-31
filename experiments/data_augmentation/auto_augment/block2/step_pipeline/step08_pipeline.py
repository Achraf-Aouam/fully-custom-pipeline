from __future__ import annotations

import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from auto_augment.block2.step_pipeline.contracts import (
    Block1Record,
    Block2Config,
    ProjectPaths,
    PromptVersion,
    ReplacementRecord,
)
from auto_augment.block2.step_pipeline.llm_clients import LightningChatClient
from auto_augment.block2.step_pipeline.prompting import collect_prompt_versions
from auto_augment.block2.step_pipeline.step01_io import (
    build_project_paths,
    dump_json,
    dump_text,
    ensure_dirs,
    find_project_root,
    load_block1_records,
    make_run_id,
    resolve_block1_results_path,
)
from auto_augment.block2.step_pipeline.step02_obfuscation import (
    json_value_to_text,
    placeholder_for,
)
from auto_augment.block2.step_pipeline.step03_ner import (
    apply_extra_placeholders,
    apply_missing_gt_inferences,
    infer_extra_placeholders,
    infer_missing_gt_keys,
)
from auto_augment.block2.step_pipeline.step03_structured_extras import (
    apply_structured_extra_placeholders,
    infer_structured_extra_placeholders,
)
from auto_augment.block2.step_pipeline.step04_semantic_review import (
    apply_semantic_review,
    run_semantic_review,
)
from auto_augment.block2.step_pipeline.step05_placeholder_map import (
    build_placeholder_map,
)
from auto_augment.block2.step_pipeline.step06_metrics import (
    evaluate_document_result,
    load_manual_vehicle_baseline,
    normalize_eval_exclusions,
    summarize_corpus_metrics,
)
from auto_augment.block2.step_pipeline.step11_ner_benchmark import (
    compute_provider_benchmark,
    write_provider_benchmark_artifacts,
)
from auto_augment.block2.step_pipeline.step12_failure_analysis import (
    extract_failure_slices,
    summarize_failure_slices,
    write_failure_artifacts,
)
from auto_augment.block2.step_pipeline.step13_template_comparison import (
    build_template_comparison,
    write_template_comparison_artifacts,
)


def _prompt_file_map(paths: ProjectPaths) -> Dict[str, Path]:
    return {
        "step03_local_extras": paths.prompts_dir
        / "step03_ner"
        / "v1_local_ner_prompt.txt",
        "step03_missing_gt": paths.prompts_dir
        / "step03_ner"
        / "v1_missing_gt_prompt.txt",
        "step04_semantic_review": paths.prompts_dir
        / "step04_review"
        / "v1_semantic_review_prompt.txt",
    }


def _records_to_json(records: Sequence[ReplacementRecord]) -> List[Dict[str, Any]]:
    return [record.to_record() for record in records]


def _extract_placeholders(text: str) -> set[str]:
    return {
        match.group(1)
        for match in re.finditer(r"\{\{([A-Za-z0-9_]+)\}\}", text)
    }


def _build_gt_records(
    template_text: str,
    sample: Block1Record,
    recovered_records: Sequence[ReplacementRecord],
) -> Tuple[List[ReplacementRecord], List[str]]:
    placeholders = _extract_placeholders(template_text)
    recovered_by_key = {item.key: item for item in recovered_records}
    records: List[ReplacementRecord] = []
    missing: List[str] = []

    for key, value in sample.gt.items():
        if key not in placeholders:
            missing.append(key)
            continue
        spans = [
            (match.start(), match.end())
            for match in re.finditer(r"\{\{([A-Za-z0-9_]+)\}\}", template_text)
            if match.group(1) == key
        ]
        recovered = recovered_by_key.get(key)
        records.append(
            ReplacementRecord(
                key=key,
                placeholder=placeholder_for(key),
                canonical_value=json_value_to_text(value),
                matched_text=(
                    recovered.matched_text
                    if recovered is not None
                    else json_value_to_text(value)
                ),
                strategy=(
                    recovered.strategy if recovered is not None else "block1_input"
                ),
                confidence=recovered.confidence if recovered is not None else 1.0,
                positions=spans,
                source_step=(
                    recovered.source_step if recovered is not None else "block1_input"
                ),
            )
        )

    return records, missing


def _rename_records(
    records: Sequence[ReplacementRecord],
    renames: Dict[str, str],
) -> List[ReplacementRecord]:
    out: List[ReplacementRecord] = []
    for record in records:
        new_key = renames.get(record.key, record.key)
        out.append(
            ReplacementRecord(
                key=new_key,
                placeholder=placeholder_for(new_key),
                canonical_value=record.canonical_value,
                matched_text=record.matched_text,
                strategy=record.strategy,
                confidence=record.confidence,
                positions=list(record.positions),
                source_step=record.source_step,
            )
        )
    return out


def _rename_hints(
    hints: Sequence[Dict[str, Any]],
    renames: Dict[str, str],
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for hint in hints:
        row = dict(hint)
        name = str(row.get("name", ""))
        if name in renames:
            row["name"] = renames[name]
        out.append(row)
    return out


def process_document(
    sample: Block1Record,
    *,
    config: Block2Config,
    client: Optional[LightningChatClient],
    prompt_files: Dict[str, Path],
    run_dir: Path,
) -> Dict[str, Any]:
    template_v1 = sample.block1_template_text
    gt_keys = list(sample.gt.keys())
    initial_placeholder_names = _extract_placeholders(template_v1)
    initial_missing_gt_keys = [key for key in gt_keys if key not in initial_placeholder_names]

    missing_inferences, missing_diag = infer_missing_gt_keys(
        sample.raw_text,
        template_v1,
        sample.gt,
        initial_missing_gt_keys,
        no_llm=config.no_llm,
        client=client,
        prompt_path=prompt_files["step03_missing_gt"],
        chunk_chars=config.chunk_chars,
    )
    template_v2, missing_records, still_missing_gt = apply_missing_gt_inferences(
        template_v1,
        missing_inferences,
    )

    extra_inferences = []
    extra_diag: Dict[str, Any] = {
        "provider": "none",
        "enabled": False,
        "reason": "extra_detection_disabled",
        "chunk_reports": [],
    }
    extra_records_step03 = []
    extra_hints_step03 = []
    template_v3 = template_v2

    if config.use_structured_extra_sweep:
        extra_inferences, extra_diag = infer_structured_extra_placeholders(
            template_v2,
            gt_keys=gt_keys,
        )
        template_v3, extra_records_step03, extra_hints_step03 = (
            apply_structured_extra_placeholders(
                template_v2,
                extra_inferences,
                source_step="step03_structured",
            )
        )
    elif config.use_local_extra_inference:
        extra_inferences, extra_diag = infer_extra_placeholders(
            template_v2,
            no_llm=config.no_llm,
            client=client,
            prompt_path=prompt_files["step03_local_extras"],
            gt_keys=gt_keys,
            chunk_chars=config.chunk_chars,
        )
        template_v3, extra_records_step03, extra_hints_step03 = apply_extra_placeholders(
            template_v2,
            extra_inferences,
            source_step="step03_local_llm",
        )

    review_output = run_semantic_review(
        template_v3,
        gt_keys=gt_keys,
        no_llm=config.no_llm,
        use_cloud_review=config.use_cloud_review,
        client=client,
        prompt_path=prompt_files["step04_semantic_review"],
        chunk_chars=config.chunk_chars,
    )
    template_v4, renames, extra_records_step04, extra_hints_step04 = apply_semantic_review(
        template_v3,
        review_output,
        gt_keys=gt_keys,
        allow_extra_placeholders=config.allow_review_extra_placeholders,
    )

    renamed_extra_records_step03 = _rename_records(extra_records_step03, renames)
    renamed_extra_hints_step03 = _rename_hints(extra_hints_step03, renames)
    gt_records, final_missing_gt_keys = _build_gt_records(
        template_v4,
        sample,
        missing_records,
    )

    extra_records = list(renamed_extra_records_step03) + list(extra_records_step04)
    extra_hints = list(renamed_extra_hints_step03) + list(extra_hints_step04)

    placeholder_map = build_placeholder_map(
        sample,
        gt_records=gt_records,
        extra_records=extra_records,
        extra_detail_hints=extra_hints,
        missing_gt_keys=final_missing_gt_keys,
        renames_applied=renames,
        global_rules=review_output.global_rules,
    )

    result = {
        "doc_id": sample.doc_id,
        "corpus_name": sample.corpus_name,
        "raw_path": str(sample.raw_path),
        "gt_path": str(sample.gt_path),
        "template_path": str(sample.template_path) if sample.template_path else "",
        "gt": sample.gt,
        "template_v1": template_v1,
        "template_v2": template_v2,
        "template_v3": template_v3,
        "template_v4": template_v4,
        "placeholder_map": placeholder_map,
        "block1_input": {
            "initial_missing_gt_keys": initial_missing_gt_keys,
            "block1_unmatched_keys": list(sample.block1_unmatched_keys),
            "block1_unmatched_reasons": dict(sample.block1_unmatched_reasons),
            "block1_validation": dict(sample.block1_validation),
        },
        "step03_missing_inferences": [item.to_record() for item in missing_inferences],
        "step03_missing_records": _records_to_json(missing_records),
        "step03_extra_inferences": [item.to_record() for item in extra_inferences],
        "step03_extra_records": _records_to_json(renamed_extra_records_step03),
        "step04_review": review_output.to_record(),
        "step04_extra_records": _records_to_json(extra_records_step04),
        "renames_applied": renames,
        "missing_gt_keys_final": list(final_missing_gt_keys),
        "diagnostics": {
            "missing_gt": missing_diag,
            "extra_inference": extra_diag,
            "review": {
                "provider": "cloud_review",
                "enabled": bool(config.use_cloud_review and not config.no_llm),
                "chunk_reports": list(review_output.chunk_reports),
            },
        },
    }
    return result


def process_corpus(
    samples: Sequence[Block1Record],
    *,
    config: Block2Config,
    client: Optional[LightningChatClient],
    prompt_files: Dict[str, Path],
    run_dir: Path,
    manual_vehicle_baseline: Optional[set[str]],
    exclusions: Dict[str, set[str]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    evaluations: List[Dict[str, Any]] = []
    total_docs = len(samples)

    if config.verbose and total_docs:
        corpus_name = samples[0].corpus_name
        print(f"[block2] corpus={corpus_name} docs={total_docs} started", flush=True)

    for index, sample in enumerate(samples, start=1):
        doc_started = time.perf_counter()
        if config.verbose:
            print(
                f"[block2] {sample.corpus_name} {index}/{total_docs} doc={sample.doc_id} running",
                flush=True,
            )

        result = process_document(
            sample,
            config=config,
            client=client,
            prompt_files=prompt_files,
            run_dir=run_dir,
        )
        evaluation = evaluate_document_result(
            result,
            exclusions=exclusions,
            manual_vehicle_extra_baseline=manual_vehicle_baseline,
        )
        result["evaluation"] = evaluation
        results.append(result)
        evaluations.append(evaluation)

        if config.write_artifacts:
            doc_dir = run_dir / sample.corpus_name / sample.doc_id
            ensure_dirs([doc_dir])
            dump_text(doc_dir / "template_v1.md", result["template_v1"])
            dump_text(doc_dir / "template_v2.md", result["template_v2"])
            dump_text(doc_dir / "template_v3.md", result["template_v3"])
            dump_text(doc_dir / "template_v4.md", result["template_v4"])
            dump_json(doc_dir / "placeholder_map.json", result["placeholder_map"])
            dump_json(doc_dir / "result.json", result)

        if config.verbose:
            elapsed = time.perf_counter() - doc_started
            print(
                (
                    f"[block2] {sample.corpus_name} {index}/{total_docs} doc={sample.doc_id} "
                    f"done in {elapsed:.1f}s "
                    f"gt_recall={evaluation.get('gt_recall_pct')} "
                    f"extra={evaluation.get('extra_placeholder_count')}"
                ),
                flush=True,
            )

    summary = summarize_corpus_metrics(evaluations)
    if samples:
        corpus = samples[0].corpus_name
        if config.verbose:
            print(f"[block2] corpus={corpus} completed", flush=True)
        return results, summary.get(corpus, {})
    return results, {}


def _build_manifest(
    *,
    run_id: str,
    config: Block2Config,
    prompt_versions: Sequence[PromptVersion],
    corpora_doc_counts: Dict[str, int],
    resolved_block1_results_path: Path,
) -> Dict[str, Any]:
    return {
        "run_id": run_id,
        "config": {
            "corpora": list(config.corpora),
            "block1_results_path": str(resolved_block1_results_path),
            "block1_run_dir": config.block1_run_dir,
            "no_llm": config.no_llm,
            "use_cloud_review": config.use_cloud_review,
            "use_structured_extra_sweep": config.use_structured_extra_sweep,
            "use_local_extra_inference": config.use_local_extra_inference,
            "allow_review_extra_placeholders": config.allow_review_extra_placeholders,
            "max_docs_per_corpus": config.max_docs_per_corpus,
            "chunk_chars": config.chunk_chars,
            "seed": config.seed,
            "write_artifacts": config.write_artifacts,
            "quality_report_mode": config.quality_report_mode,
            "failure_analysis_mode": config.failure_analysis_mode,
            "compare_templates_mode": config.compare_templates_mode,
            "failure_low_confidence_threshold": config.failure_low_confidence_threshold,
            "failure_vehicle_coverage_threshold": config.failure_vehicle_coverage_threshold,
        },
        "model_routes": {
            "step03_local_semantic_inference": "lightning-ai/gpt-oss-20b",
            "step04_cloud_review": "google/gemini-3-flash-preview",
        },
        "prompt_versions": [item.to_record() for item in prompt_versions],
        "corpora_doc_counts": corpora_doc_counts,
    }


def _build_post_run_reports(
    *,
    config: Block2Config,
    run_id: str,
    run_dir: Path,
    all_results: Sequence[Dict[str, Any]],
    manual_vehicle_baseline: Optional[set[str]],
    block1_results_path: Path,
) -> Dict[str, Any]:
    report_payload: Dict[str, Any] = {}
    report_artifacts: Dict[str, Dict[str, str]] = {}

    if config.quality_report_mode:
        quality = compute_provider_benchmark(
            all_results,
            manual_vehicle_extra_baseline=manual_vehicle_baseline,
        )
        report_payload["quality_report"] = quality
        if config.write_artifacts:
            report_artifacts["quality_report"] = write_provider_benchmark_artifacts(
                quality,
                run_dir=run_dir,
                run_id=run_id,
            )

    if config.failure_analysis_mode:
        slices = extract_failure_slices(
            all_results,
            low_confidence_threshold=config.failure_low_confidence_threshold,
            vehicle_coverage_threshold=config.failure_vehicle_coverage_threshold,
        )
        summary = summarize_failure_slices(slices)
        report_payload["failure_analysis"] = {
            "summary": summary,
            "slice_count": len(slices),
        }
        if config.write_artifacts:
            report_artifacts["failure_analysis"] = write_failure_artifacts(
                slices,
                summary,
                run_dir=run_dir,
                run_id=run_id,
            )

    if config.compare_templates_mode:
        comparison = build_template_comparison(
            all_results,
            block1_results_path=str(block1_results_path),
            manual_vehicle_extra_baseline=manual_vehicle_baseline,
        )
        report_payload["template_comparison"] = {
            "corpus_summary": comparison.get("corpus_summary", {}),
            "docs_with_block1": comparison.get("docs_with_block1", 0),
            "has_vehicle_manual_baseline": bool(comparison.get("vehicle_manual_baseline")),
        }
        if config.write_artifacts:
            report_artifacts["template_comparison"] = (
                write_template_comparison_artifacts(
                    comparison,
                    run_dir=run_dir,
                    run_id=run_id,
                )
            )

    return {
        "report_payload": report_payload,
        "report_artifacts": report_artifacts,
    }


def run_block2(config: Block2Config) -> Dict[str, Any]:
    random.seed(config.seed)
    run_started = time.perf_counter()

    project_root = find_project_root()
    paths = build_project_paths(project_root)
    ensure_dirs([paths.artifact_dir, paths.runs_dir, paths.cache_dir])

    resolved_block1_results_path = resolve_block1_results_path(
        project_root,
        block1_results_path=config.block1_results_path,
        block1_run_dir=config.block1_run_dir,
    )
    discovered = load_block1_records(
        resolved_block1_results_path,
        corpora=config.corpora,
        max_docs_per_corpus=config.max_docs_per_corpus,
    )

    run_id = make_run_id(prefix="block2")
    run_dir = paths.runs_dir / run_id
    ensure_dirs([run_dir])

    prompt_files = _prompt_file_map(paths)
    prompt_versions = collect_prompt_versions(prompt_files)

    if config.verbose:
        discovered_counts = {key: len(value) for key, value in discovered.items()}
        print(
            (
                f"[block2] run start corpora={list(config.corpora)} "
                f"docs={discovered_counts} no_llm={config.no_llm} "
                f"cloud_review={config.use_cloud_review}"
            ),
            flush=True,
        )

    manual_vehicle_baseline = load_manual_vehicle_baseline(project_root)
    exclusions = normalize_eval_exclusions()
    client: Optional[LightningChatClient] = None
    if not config.no_llm:
        client = LightningChatClient()

    all_results: List[Dict[str, Any]] = []
    corpus_summaries: Dict[str, Dict[str, Any]] = {}
    for corpus_name, samples in discovered.items():
        results, summary = process_corpus(
            samples,
            config=config,
            client=client,
            prompt_files=prompt_files,
            run_dir=run_dir,
            manual_vehicle_baseline=manual_vehicle_baseline,
            exclusions=exclusions,
        )
        all_results.extend(results)
        corpus_summaries[corpus_name] = summary

    manifest = _build_manifest(
        run_id=run_id,
        config=config,
        prompt_versions=prompt_versions,
        corpora_doc_counts={key: len(value) for key, value in discovered.items()},
        resolved_block1_results_path=resolved_block1_results_path,
    )

    summary = {
        "run_id": run_id,
        "docs_total": len(all_results),
        "corpus_summaries": corpus_summaries,
    }

    post_reports = _build_post_run_reports(
        config=config,
        run_id=run_id,
        run_dir=run_dir,
        all_results=all_results,
        manual_vehicle_baseline=manual_vehicle_baseline,
        block1_results_path=resolved_block1_results_path,
    )
    if post_reports["report_payload"]:
        summary["reports"] = post_reports["report_payload"]
    if post_reports["report_artifacts"]:
        summary["report_artifacts"] = post_reports["report_artifacts"]

    if config.write_artifacts:
        dump_json(run_dir / "run_manifest.json", manifest)
        dump_json(run_dir / "summary.json", summary)

    if config.verbose:
        elapsed = time.perf_counter() - run_started
        print(
            f"[block2] run complete run_id={run_id} docs={len(all_results)} elapsed_s={elapsed:.1f}",
            flush=True,
        )

    return {
        "project_root": str(project_root),
        "run_dir": str(run_dir),
        "manifest": manifest,
        "summary": summary,
        "results": all_results,
    }
