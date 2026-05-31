"""Unified pipeline orchestrator for data augmentation.

Runs Block 1 -> Block 2 -> (optional) LLM-gen -> Block 3 as a single pipeline,
merging template-based and LLM-generated skeletons into one rich dataset.

Input sources:
    1. Existing raw/gt folders
    2. A raw export bundle.zip
    3. A jobs DB path, exported internally via the lineage snapshot bridge
"""
from __future__ import annotations

import argparse
import shutil
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple


@dataclass(frozen=True)
class OrchestratorConfig:
    # ── Source data ───────────────────────────────────────────────────
    raw_dir: Optional[str] = None
    gt_dir: Optional[str] = None
    corpus: str = "default"
    template_dir: Optional[str] = None
    bundle_path: Optional[str] = None
    db_path: Optional[str] = None
    artifacts_root: Optional[str] = None
    raw_export_completed_only: bool = True
    raw_export_include_unreviewed: bool = False
    raw_export_include_augmented: bool = False
    raw_export_augmentation_eligible_only: bool = True
    raw_export_document_ids: Tuple[str, ...] = ()
    raw_export_created_by: str = "run-all"
    raw_export_note: Optional[str] = None

    # ── Block 1 tuning ───────────────────────────────────────────────
    fuzzy_threshold: float = 84.0
    top_k: int = 6

    # ── Block 2 tuning ───────────────────────────────────────────────
    disable_cloud_review: bool = False
    disable_structured_extra_sweep: bool = False
    allow_review_extras: bool = False
    block2_max_docs_per_corpus: Optional[int] = None
    chunk_chars: int = 2600
    semantic_review_prompt_path: Optional[str] = None

    # ── LLM Generation ───────────────────────────────────────────────
    enable_llm_gen: bool = True
    llm_gen_model: str = "google/gemini-3-flash-preview"
    ready_strategy: str = "A"
    max_few_shot: int = 3
    source_data_dir: Optional[str] = None

    # Per-mode doc counts (0 = disabled)
    ready_similar_count: int = 2
    skeleton_similar_count: int = 3
    ready_novel_count: int = 1
    skeleton_novel_count: int = 2

    # ── Block 3 tuning ───────────────────────────────────────────────
    samples_per_skeleton: int = 10
    block3_max_docs_per_corpus: Optional[int] = None
    bow_model: str = "lightning-ai/gpt-oss-20b"
    codegen_model: str = "google/gemini-3.1-pro-preview"
    sandbox_policy: str = "mostly_open"
    no_cache: bool = False
    resume_run_dir: Optional[str] = None
    bow_max_retries: int = 2
    bow_retry_backoff_s: float = 1.5
    render_surface_forms: bool = True
    apply_ocr_noise: bool = False
    ocr_noise_level: float = 0.02
    per_occurrence_variation: bool = True
    apply_layout_perturbation: bool = False
    layout_perturbation_intensity: float = 0.3
    field_aware_ocr_noise: bool = False
    batch_bow_calls: bool = False
    bow_prompt_path: Optional[str] = None
    codegen_prompt_path: Optional[str] = None

    # ── Shared ────────────────────────────────────────────────────────
    no_llm: bool = False
    llm_max_workers: int = 1
    output_dir: str = "output/augmentation"
    seed: int = 42


def run_all(config: OrchestratorConfig) -> Dict[str, Any]:
    """Run the full augmentation pipeline."""
    output_base = Path(config.output_dir)
    output_base.mkdir(parents=True, exist_ok=True)

    resolved_config, input_info = _resolve_input_sources(config, output_base)
    corpora = tuple(c.strip() for c in resolved_config.corpus.split(",") if c.strip())
    results: Dict[str, Any] = {"input_source": input_info}

    block1_result = _run_block1(resolved_config, output_base, corpora)
    results["block1"] = block1_result
    if not block1_result:
        return results

    block2_result = _run_block2(resolved_config, output_base, block1_result)
    results["block2"] = block2_result
    block2_run_dir = Path(block2_result["run_dir"])

    llm_source_dir = _resolve_llm_source_dir(
        resolved_config,
        output_base=output_base,
        block2_run_dir=block2_run_dir,
    )
    results["llm_source_dir"] = str(llm_source_dir)
    llm_config = replace(resolved_config, source_data_dir=str(llm_source_dir))

    ready_jsonl_path: Optional[str] = None
    skeleton_run_dir: Optional[str] = None
    if llm_config.enable_llm_gen and not llm_config.no_llm:
        mode_counts = _build_mode_counts(llm_config)
        if mode_counts:
            llm_gen_result = _run_llm_gen(llm_config, output_base, corpora, mode_counts)
            results["llm_gen"] = llm_gen_result
            skeleton_run_dir = llm_gen_result.get("skeleton_run_dir")
            ready_jsonl_path = llm_gen_result.get("ready_jsonl_path")
        else:
            print("  LLM gen enabled but all mode counts are 0 — skipping", flush=True)

    if skeleton_run_dir:
        _phase_header("PHASE 4", "Merging Skeleton Sources")
        merged_dir = output_base / "merged_skeletons"
        _merge_skeleton_dirs(block2_run_dir, Path(skeleton_run_dir), merged_dir)
        block3_input_dir = str(merged_dir)
        b2_count = sum(1 for _ in _iter_doc_dirs(block2_run_dir))
        llm_count = sum(1 for _ in _iter_doc_dirs(Path(skeleton_run_dir)))
        print(f"  Merged {b2_count} Block-2 + {llm_count} LLM-gen skeletons\n", flush=True)
    else:
        block3_input_dir = str(block2_run_dir)

    block3_result = _run_block3(llm_config, output_base, corpora, block3_input_dir)
    results["block3"] = block3_result

    if ready_jsonl_path and Path(ready_jsonl_path).is_file():
        _phase_header("PHASE 6", "Merging Ready + Block-3 Datasets")
        block3_dataset = Path(block3_result["run_dir"]) / "dataset.jsonl"
        merged_path = Path(block3_result["run_dir"]) / "dataset_merged.jsonl"
        merged_count = _merge_datasets(block3_dataset, Path(ready_jsonl_path), merged_path)
        print(f"  Merged dataset: {merged_count} total rows -> {merged_path}\n", flush=True)
        results["merged_dataset"] = str(merged_path)
        results["merged_rows"] = merged_count

    _print_final_summary(results)
    return results


def _resolve_input_sources(
    config: OrchestratorConfig,
    output_base: Path,
) -> tuple[OrchestratorConfig, Dict[str, Any]]:
    has_raw_gt = bool(config.raw_dir and config.gt_dir)
    has_bundle = bool(config.bundle_path)
    has_db = bool(config.db_path)
    mode_count = sum((has_raw_gt, has_bundle, has_db))

    if mode_count != 1:
        raise ValueError(
            "Provide exactly one input source: raw+gt folders, --bundle-path, or --db-path."
        )

    if has_raw_gt:
        return config, {
            "mode": "raw_gt",
            "raw_dir": str(Path(config.raw_dir).resolve()),
            "gt_dir": str(Path(config.gt_dir).resolve()),
        }

    if has_db:
        bundle_path, snapshot = _create_bundle_from_db(config)
        source_kind = "db"
        info: Dict[str, Any] = {
            "mode": "db",
            "db_path": str(Path(config.db_path).resolve()),
            "bundle_path": str(bundle_path.resolve()),
            "snapshot_id": snapshot["snapshot_id"],
        }
    else:
        bundle_path = Path(config.bundle_path).resolve()
        source_kind = "bundle"
        info = {
            "mode": "bundle",
            "bundle_path": str(bundle_path),
        }

    if not bundle_path.is_file():
        raise ValueError(f"Bundle not found: {bundle_path}")

    prepared_dir = output_base / "prepared_seeds"
    if prepared_dir.exists():
        shutil.rmtree(prepared_dir)

    from pipeline.data_augmentation.prepare_seeds import prepare_seeds_from_bundle

    prepared_summary = prepare_seeds_from_bundle(
        bundle_path,
        prepared_dir,
        corpus_name=config.corpus,
    )
    info["prepared_dir"] = str(prepared_dir.resolve())
    info["prepared_count"] = prepared_summary["prepared_count"]
    info["seed_ids"] = prepared_summary["seed_ids"]
    info["source_kind"] = source_kind

    return (
        replace(
            config,
            raw_dir=str(prepared_dir / "raw"),
            gt_dir=str(prepared_dir / "gt"),
        ),
        info,
    )


def _create_bundle_from_db(config: OrchestratorConfig) -> tuple[Path, Dict[str, Any]]:
    from pipeline.storage import JobStore

    db_path = Path(config.db_path).resolve()
    if not db_path.is_file():
        raise ValueError(f"DB path not found: {db_path}")

    artifacts_root = (
        Path(config.artifacts_root).resolve()
        if config.artifacts_root
        else db_path.parent / "artifacts"
    )
    store = JobStore(db_path=str(db_path), artifacts_root=str(artifacts_root))
    snapshot = store.create_raw_export_snapshot(
        filters={
            "completed_only": config.raw_export_completed_only,
            "include_unreviewed": config.raw_export_include_unreviewed,
            "include_augmented": config.raw_export_include_augmented,
            "augmentation_eligible_only": config.raw_export_augmentation_eligible_only,
            "document_ids": list(config.raw_export_document_ids) or None,
        },
        created_by=config.raw_export_created_by,
        note=config.raw_export_note,
    )
    bundle_path = store.get_export_bundle_path(snapshot["snapshot_id"])
    if bundle_path is None:
        raise ValueError(f"Bundle path missing for snapshot {snapshot['snapshot_id']}")
    return bundle_path, snapshot


def _resolve_llm_source_dir(
    config: OrchestratorConfig,
    *,
    output_base: Path,
    block2_run_dir: Path,
) -> Path:
    if config.source_data_dir:
        return Path(config.source_data_dir)

    source_root = output_base / "llm_source"
    if source_root.exists():
        shutil.rmtree(source_root)

    raw_dir = Path(config.raw_dir)
    gt_dir = Path(config.gt_dir)
    for corpus_dir in block2_run_dir.iterdir():
        if not corpus_dir.is_dir():
            continue
        dest_corpus = source_root / corpus_dir.name
        dest_corpus.mkdir(parents=True, exist_ok=True)
        for doc_dir in corpus_dir.iterdir():
            if not doc_dir.is_dir():
                continue
            template_path = doc_dir / "template_v4.md"
            raw_path = raw_dir / f"{doc_dir.name}.md"
            gt_path = gt_dir / f"{doc_dir.name}.json"
            if not template_path.is_file() or not raw_path.is_file() or not gt_path.is_file():
                continue
            shutil.copy2(template_path, dest_corpus / f"{doc_dir.name}.md")
            shutil.copy2(raw_path, dest_corpus / f"{doc_dir.name}_og.md")
            shutil.copy2(gt_path, dest_corpus / f"{doc_dir.name}.json")
    return source_root


def _run_block1(
    config: OrchestratorConfig,
    output_base: Path,
    corpora: Sequence[str],
) -> Dict[str, Any]:
    from pipeline.data_augmentation.block1.__main__ import discover_samples
    from pipeline.data_augmentation.block1.pipeline import dump_json, process_corpus

    _phase_header("PHASE 1", "Block 1 — GT Reverse Matching")

    raw_dir = Path(config.raw_dir)
    gt_dir = Path(config.gt_dir)
    template_dir = Path(config.template_dir) if config.template_dir else None
    block1_output = output_base / "block1"
    block1_output.mkdir(parents=True, exist_ok=True)

    samples = discover_samples(raw_dir, gt_dir, template_dir, config.corpus)
    if not samples:
        print(f"  No paired raw/GT samples found in {raw_dir} + {gt_dir}", file=sys.stderr)
        return {}

    print(f"  Discovered {len(samples)} samples in corpus '{config.corpus}'", flush=True)
    block1_results, block1_summary = process_corpus(
        samples,
        output_dir=block1_output,
        top_k=config.top_k,
        fuzzy_acceptance_threshold=config.fuzzy_threshold,
    )

    block1_results_path = block1_output / "block1_results.json"
    dump_json(
        block1_results_path,
        {
            "corpus": config.corpus,
            "results": block1_results,
            "summary": block1_summary,
        },
    )

    matched = block1_summary.get("gt_keys_matched", 0)
    total = block1_summary.get("gt_keys_total", 0)
    pct = round(matched / total * 100, 1) if total else 0.0
    print(f"  Done. {matched}/{total} GT keys matched ({pct}%)\n", flush=True)
    return {
        "run_dir": str(block1_output),
        "results_path": str(block1_results_path),
        "summary": block1_summary,
    }


def _run_block2(
    config: OrchestratorConfig,
    output_base: Path,
    block1_result: Dict[str, Any],
) -> Dict[str, Any]:
    from pipeline.data_augmentation.block2.__main__ import load_block1_records
    from pipeline.data_augmentation.block2.contracts import Block2Config
    from pipeline.data_augmentation.block2.pipeline import run_block2

    _phase_header("PHASE 2", "Block 2 — Template Hardening")

    block1_results_path = Path(block1_result["results_path"])
    records_by_corpus = load_block1_records(
        block1_results_path,
        max_docs_per_corpus=config.block2_max_docs_per_corpus,
    )

    block2_config = Block2Config(
        corpora=tuple(records_by_corpus.keys()),
        block1_results_path=str(block1_results_path),
        no_llm=config.no_llm,
        use_cloud_review=not config.disable_cloud_review,
        use_structured_extra_sweep=not config.disable_structured_extra_sweep,
        allow_review_extra_placeholders=config.allow_review_extras,
        max_docs_per_corpus=config.block2_max_docs_per_corpus,
        chunk_chars=config.chunk_chars,
        llm_max_workers=config.llm_max_workers,
        semantic_review_prompt_path=config.semantic_review_prompt_path,
        output_dir=str(output_base / "block2"),
    )
    block2_result = run_block2(block2_config, records_by_corpus)
    print(f"  Done. Run dir: {block2_result['run_dir']}\n", flush=True)
    return {
        "run_dir": block2_result["run_dir"],
        "summary": block2_result.get("summary", {}),
    }


def _run_llm_gen(
    config: OrchestratorConfig,
    output_base: Path,
    corpora: Sequence[str],
    mode_counts: Tuple[Tuple[str, int], ...],
) -> Dict[str, Any]:
    from pipeline.data_augmentation.llm_gen.contracts import LlmGenConfig
    from pipeline.data_augmentation.llm_gen.pipeline import run_llm_gen

    _phase_header("PHASE 3", "LLM Generation")

    llm_gen_config = LlmGenConfig(
        corpora=corpora,
        mode_counts=mode_counts,
        model=config.llm_gen_model,
        ready_strategy=config.ready_strategy,
        max_few_shot=config.max_few_shot,
        source_data_dir=config.source_data_dir,
        output_dir=str(output_base / "llm_gen"),
        seed=config.seed,
    )
    result = run_llm_gen(llm_gen_config)
    print(flush=True)
    return result


def _run_block3(
    config: OrchestratorConfig,
    output_base: Path,
    corpora: Sequence[str],
    block3_input_dir: str,
) -> Dict[str, Any]:
    from pipeline.data_augmentation.block3.contracts import Block3Config
    from pipeline.data_augmentation.block3.pipeline import run_block3

    _phase_header("PHASE 5", "Block 3 — Factory Generation & Filling")

    block3_config = Block3Config(
        corpora=corpora,
        block2_run_dir=block3_input_dir,
        samples_per_skeleton=config.samples_per_skeleton,
        max_docs_per_corpus=config.block3_max_docs_per_corpus,
        bow_model=config.bow_model,
        codegen_model=config.codegen_model,
        sandbox_policy=config.sandbox_policy,
        bow_max_retries=config.bow_max_retries,
        bow_retry_backoff_s=config.bow_retry_backoff_s,
        cache_enabled=not config.no_cache,
        render_surface_forms=config.render_surface_forms,
        apply_ocr_noise=config.apply_ocr_noise,
        ocr_noise_level=config.ocr_noise_level,
        per_occurrence_variation=config.per_occurrence_variation,
        apply_layout_perturbation=config.apply_layout_perturbation,
        layout_perturbation_intensity=config.layout_perturbation_intensity,
        field_aware_ocr_noise=config.field_aware_ocr_noise,
        batch_bow_calls=config.batch_bow_calls,
        bow_prompt_path=config.bow_prompt_path,
        codegen_prompt_path=config.codegen_prompt_path,
        resume_run_dir=config.resume_run_dir,
        no_llm=config.no_llm,
        llm_max_workers=config.llm_max_workers,
        output_dir=str(output_base / "block3"),
        seed=config.seed,
    )
    block3_result = run_block3(block3_config)
    print(f"  Done. Run dir: {block3_result['run_dir']}\n", flush=True)
    return {
        "run_dir": block3_result["run_dir"],
        "summary": block3_result.get("summary", {}),
    }


def _iter_doc_dirs(parent: Path):
    if not parent.is_dir():
        return
    for corpus_dir in parent.iterdir():
        if not corpus_dir.is_dir():
            continue
        for doc_dir in corpus_dir.iterdir():
            if doc_dir.is_dir() and (doc_dir / "template_v4.md").is_file():
                yield doc_dir


def _merge_skeleton_dirs(block2_dir: Path, llm_dir: Path, merged_dir: Path) -> None:
    merged_dir.mkdir(parents=True, exist_ok=True)
    for source_dir in (block2_dir, llm_dir):
        if not source_dir.is_dir():
            continue
        for corpus_dir in source_dir.iterdir():
            if not corpus_dir.is_dir():
                continue
            dest_corpus = merged_dir / corpus_dir.name
            dest_corpus.mkdir(exist_ok=True)
            for doc_dir in corpus_dir.iterdir():
                if doc_dir.is_dir():
                    shutil.copytree(doc_dir, dest_corpus / doc_dir.name, dirs_exist_ok=True)


def _merge_datasets(block3_jsonl: Path, ready_jsonl: Path, output_path: Path) -> int:
    lines: list[str] = []
    for src in (block3_jsonl, ready_jsonl):
        if src.is_file():
            text = src.read_text(encoding="utf-8").strip()
            if text:
                lines.extend(text.splitlines())
    output_path.write_text("\n".join(lines) + "\n" if lines else "", encoding="utf-8")
    return len(lines)


def _build_mode_counts(config: OrchestratorConfig) -> Tuple[Tuple[str, int], ...]:
    pairs = [
        ("mode1_similar_ready", config.ready_similar_count),
        ("mode2_similar_skeleton", config.skeleton_similar_count),
        ("mode3_novel_ready", config.ready_novel_count),
        ("mode4_novel_skeleton", config.skeleton_novel_count),
    ]
    return tuple((mode, count) for mode, count in pairs if count > 0)


def _phase_header(label: str, description: str) -> None:
    print("=" * 60, flush=True)
    print(f"{label} — {description}", flush=True)
    print("=" * 60, flush=True)


def _print_final_summary(results: Dict[str, Any]) -> None:
    print("=" * 60, flush=True)
    print("PIPELINE COMPLETE", flush=True)
    print("=" * 60, flush=True)

    input_source = results.get("input_source")
    if isinstance(input_source, dict):
        print(f"  input_source: {input_source.get('mode', '?')}", flush=True)

    for stage in ("block1", "block2", "llm_gen", "block3"):
        data = results.get(stage)
        if not data or not isinstance(data, dict):
            continue
        run_dir = data.get("run_dir", "")
        summary = data.get("summary", {})
        print(f"  {stage}: {run_dir}", flush=True)
        if stage == "block1":
            print(
                f"    GT keys matched: {summary.get('gt_keys_matched', '?')}/"
                f"{summary.get('gt_keys_total', '?')}",
                flush=True,
            )
        elif stage == "llm_gen":
            print(
                f"    Parsed: {summary.get('parsed_ok', '?')}/"
                f"{summary.get('total_trials', '?')}",
                flush=True,
            )
            print(
                f"    Skeletons: {summary.get('skeletons_generated', 0)}"
                f"  Ready: {summary.get('ready_rows_generated', 0)}",
                flush=True,
            )
        elif stage == "block3":
            print(f"    Dataset rows: {summary.get('dataset_rows', '?')}", flush=True)

    if "merged_dataset" in results:
        print(
            f"\n  Final merged dataset: {results['merged_dataset']}"
            f" ({results.get('merged_rows', '?')} rows)",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified augmentation pipeline: Block 1 -> 2 -> (LLM gen) -> 3",
    )

    src = parser.add_argument_group("source data")
    src.add_argument("--raw-dir", default=None, help="Directory with raw OCR .md files")
    src.add_argument("--gt-dir", default=None, help="Directory with ground-truth .json files")
    src.add_argument("--bundle-path", default=None, help="Path to a raw export bundle.zip")
    src.add_argument("--db-path", default=None, help="Path to the jobs SQLite DB")
    src.add_argument("--artifacts-root", default=None, help="Artifacts root for DB-backed exports")
    src.add_argument("--corpus", default="default", help="Corpus name or comma-separated names")
    src.add_argument("--template-dir", default=None, help="Optional directory with template .md files")

    export_group = parser.add_argument_group("DB export filters")
    export_group.add_argument(
        "--completed-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Export only completed jobs when using --db-path",
    )
    export_group.add_argument(
        "--include-unreviewed",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include unreviewed jobs in DB export mode",
    )
    export_group.add_argument(
        "--include-augmented",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include augmented datasets in DB export mode",
    )
    export_group.add_argument(
        "--augmentation-eligible-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Restrict DB exports to augmentation-eligible jobs",
    )
    export_group.add_argument(
        "--document-id",
        dest="document_ids",
        action="append",
        default=[],
        help="Document id filter for DB export mode; can be repeated",
    )
    export_group.add_argument("--export-created-by", default="run-all", help="DB export created_by value")
    export_group.add_argument("--export-note", default=None, help="Optional DB export note")

    b1 = parser.add_argument_group("Block 1 — GT reverse matching")
    b1.add_argument("--fuzzy-threshold", type=float, default=84.0, help="Fuzzy acceptance threshold")
    b1.add_argument("--top-k", type=int, default=6, help="Top-k fuzzy candidates")

    b2 = parser.add_argument_group("Block 2 — template hardening")
    b2.add_argument("--disable-cloud-review", action="store_true", help="Skip LLM semantic review in Block 2")
    b2.add_argument("--disable-structured-extra-sweep", action="store_true", help="Skip structured extras in Block 2")
    b2.add_argument("--allow-review-extras", action="store_true", help="Allow extra placeholders suggested by review")
    b2.add_argument("--block2-max-docs-per-corpus", type=int, default=None, help="Cap Block 2 docs loaded per corpus")
    b2.add_argument("--chunk-chars", type=int, default=2600, help="Block 2 LLM chunk size")
    b2.add_argument("--semantic-review-prompt-path", default=None, help="Custom Block 2 semantic review prompt path")

    lg = parser.add_argument_group("LLM generation")
    lg_switch = lg.add_mutually_exclusive_group()
    lg_switch.add_argument("--enable-llm-gen", dest="enable_llm_gen", action="store_true", default=True, help="Enable LLM doc generation")
    lg_switch.add_argument("--no-llm-gen", dest="enable_llm_gen", action="store_false", help="Disable LLM doc generation")
    lg.add_argument("--llm-gen-model", default="google/gemini-3-flash-preview", help="LLM model for generation")
    lg.add_argument("--ready-strategy", choices=["A", "B"], default="A", help="Ready-mode prompt strategy")
    lg.add_argument("--max-few-shot", type=int, default=3, help="Max few-shot examples in prompt")
    lg.add_argument("--source-data-dir", default=None, help="Override few-shot source directory")

    mc = parser.add_argument_group("per-mode document counts")
    mc.add_argument("--ready-similar", type=int, default=2, metavar="N", help="Mode 1 count")
    mc.add_argument("--skeleton-similar", type=int, default=3, metavar="N", help="Mode 2 count")
    mc.add_argument("--ready-novel", type=int, default=1, metavar="N", help="Mode 3 count")
    mc.add_argument("--skeleton-novel", type=int, default=2, metavar="N", help="Mode 4 count")

    b3 = parser.add_argument_group("Block 3 — factory generation & filling")
    b3.add_argument("--samples-per-skeleton", type=int, default=10, help="Filled samples per skeleton")
    b3.add_argument(
        "--max-docs-per-corpus",
        "--block3-max-docs-per-corpus",
        dest="block3_max_docs_per_corpus",
        type=int,
        default=None,
        help="Cap Block 3 skeletons loaded per corpus",
    )
    b3.add_argument("--bow-model", default="lightning-ai/gpt-oss-20b", help="BOW LLM model")
    b3.add_argument("--codegen-model", default="google/gemini-3.1-pro-preview", help="CodeGen LLM model")
    b3.add_argument("--sandbox-policy", default="mostly_open", choices=["strict", "mostly_open"])
    b3.add_argument("--no-cache", action="store_true", help="Disable Block 3 cache")
    b3.add_argument("--resume-run-dir", default=None, help="Resume an existing Block 3 run dir")
    b3.add_argument("--bow-max-retries", type=int, default=2, help="BOW retry count")
    b3.add_argument("--bow-retry-backoff-s", type=float, default=1.5, help="BOW retry backoff")
    b3.add_argument("--render-surface-forms", action=argparse.BooleanOptionalAction, default=True)
    b3.add_argument("--apply-ocr-noise", action=argparse.BooleanOptionalAction, default=False)
    b3.add_argument("--ocr-noise-level", type=float, default=0.02)
    b3.add_argument("--per-occurrence-variation", action=argparse.BooleanOptionalAction, default=True)
    b3.add_argument("--apply-layout-perturbation", action=argparse.BooleanOptionalAction, default=False)
    b3.add_argument("--layout-perturbation-intensity", type=float, default=0.3)
    b3.add_argument("--field-aware-ocr-noise", action=argparse.BooleanOptionalAction, default=False)
    b3.add_argument("--batch-bow-calls", action=argparse.BooleanOptionalAction, default=False)
    b3.add_argument("--bow-prompt-path", default=None)
    b3.add_argument("--codegen-prompt-path", default=None)

    shared = parser.add_argument_group("shared")
    shared.add_argument("--no-llm", action="store_true", help="Disable ALL LLM calls pipeline-wide")
    shared.add_argument("--llm-max-workers", type=int, default=1, help="Parallel LLM workers")
    shared.add_argument("--output-dir", default="output/augmentation", help="Output base directory")
    shared.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()

    try:
        config = OrchestratorConfig(
            raw_dir=args.raw_dir,
            gt_dir=args.gt_dir,
            corpus=args.corpus,
            template_dir=args.template_dir,
            bundle_path=args.bundle_path,
            db_path=args.db_path,
            artifacts_root=args.artifacts_root,
            raw_export_completed_only=args.completed_only,
            raw_export_include_unreviewed=args.include_unreviewed,
            raw_export_include_augmented=args.include_augmented,
            raw_export_augmentation_eligible_only=args.augmentation_eligible_only,
            raw_export_document_ids=tuple(args.document_ids),
            raw_export_created_by=args.export_created_by,
            raw_export_note=args.export_note,
            fuzzy_threshold=args.fuzzy_threshold,
            top_k=args.top_k,
            disable_cloud_review=args.disable_cloud_review,
            disable_structured_extra_sweep=args.disable_structured_extra_sweep,
            allow_review_extras=args.allow_review_extras,
            block2_max_docs_per_corpus=args.block2_max_docs_per_corpus,
            chunk_chars=args.chunk_chars,
            semantic_review_prompt_path=args.semantic_review_prompt_path,
            enable_llm_gen=args.enable_llm_gen,
            llm_gen_model=args.llm_gen_model,
            ready_strategy=args.ready_strategy,
            max_few_shot=args.max_few_shot,
            source_data_dir=args.source_data_dir,
            ready_similar_count=args.ready_similar,
            skeleton_similar_count=args.skeleton_similar,
            ready_novel_count=args.ready_novel,
            skeleton_novel_count=args.skeleton_novel,
            samples_per_skeleton=args.samples_per_skeleton,
            block3_max_docs_per_corpus=args.block3_max_docs_per_corpus,
            bow_model=args.bow_model,
            codegen_model=args.codegen_model,
            sandbox_policy=args.sandbox_policy,
            no_cache=args.no_cache,
            resume_run_dir=args.resume_run_dir,
            bow_max_retries=args.bow_max_retries,
            bow_retry_backoff_s=args.bow_retry_backoff_s,
            render_surface_forms=args.render_surface_forms,
            apply_ocr_noise=args.apply_ocr_noise,
            ocr_noise_level=args.ocr_noise_level,
            per_occurrence_variation=args.per_occurrence_variation,
            apply_layout_perturbation=args.apply_layout_perturbation,
            layout_perturbation_intensity=args.layout_perturbation_intensity,
            field_aware_ocr_noise=args.field_aware_ocr_noise,
            batch_bow_calls=args.batch_bow_calls,
            bow_prompt_path=args.bow_prompt_path,
            codegen_prompt_path=args.codegen_prompt_path,
            no_llm=args.no_llm,
            llm_max_workers=args.llm_max_workers,
            output_dir=args.output_dir,
            seed=args.seed,
        )
        run_all(config)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
