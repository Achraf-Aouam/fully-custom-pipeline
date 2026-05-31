"""LLM-based document generation pipeline.

Orchestrates few-shot loading, prompt building, LLM calls, response parsing,
and output writing for all 4 modes.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from pipeline.data_augmentation.llm_client import LLMClient

from .contracts import (
    READY_MODES,
    SKELETON_MODES,
    GeneratedDoc,
    LlmGenConfig,
    LlmGenMode,
)
from .few_shot import load_few_shot_examples
from .prompts import get_prompt_builder
from .parsers import parse_ready_response, parse_skeleton_response
from .bridge import (
    ready_to_jsonl_row,
    skeleton_to_record,
    write_skeletons_to_disk,
)


_DEFAULT_SOURCE_DATA_DIR = (
    Path(__file__).resolve().parents[3]
    / "experiments"
    / "data_augmentation"
    / "datasets"
    / "source"
)


def _resolve_source_dir(config: LlmGenConfig) -> Path:
    if config.source_data_dir:
        return Path(config.source_data_dir)
    return _DEFAULT_SOURCE_DATA_DIR


def _effective_strategy(mode: str, ready_strategy: str) -> str:
    """Return the effective strategy for a mode.

    Skeleton modes always use "C"; ready modes use the configured strategy.
    """
    mode_values = {m.value for m in SKELETON_MODES}
    if mode in mode_values:
        return "C"
    return ready_strategy


def _is_ready_mode(mode: str) -> bool:
    return mode in {m.value for m in READY_MODES}


def generate_single(
    client: LLMClient,
    model: str,
    mode: str,
    corpus: str,
    doc_index: int,
    examples: List[Dict[str, str]],
    strategy: str = "A",
) -> GeneratedDoc:
    """Run a single LLM generation and parse the result.

    Returns a ``GeneratedDoc`` with parsed fields populated.
    """
    prompt_builder = get_prompt_builder(mode, strategy)
    prompt = prompt_builder(examples, corpus)

    print(
        f"  [{mode}] [{model.split('/')[-1]}] [{corpus}] "
        f"doc#{doc_index} strategy={strategy} ...",
        flush=True,
    )

    try:
        response_text, meta = client.chat_with_model(model, prompt)
    except Exception as exc:
        return GeneratedDoc(
            mode=mode,
            model=model,
            corpus=corpus,
            doc_index=doc_index,
            strategy=strategy,
            raw_response="",
            elapsed_s=0.0,
            prompt_chars=len(prompt),
            response_chars=0,
            parse_ok=False,
            notes=f"LLM error: {exc}",
        )

    doc = GeneratedDoc(
        mode=mode,
        model=model,
        corpus=corpus,
        doc_index=doc_index,
        strategy=strategy,
        raw_response=response_text,
        elapsed_s=round(meta.elapsed_s, 2),
        prompt_chars=meta.prompt_chars,
        response_chars=meta.response_chars,
    )

    # Parse based on mode type
    if _is_ready_mode(mode):
        parsed = parse_ready_response(response_text)
        doc.document_text = parsed["document_text"]
        doc.gt_json = parsed["gt_json"]
        doc.parse_ok = parsed["parse_ok"]
        doc.placeholder_contamination = parsed["placeholder_contamination"]
        doc.contaminated_placeholders = parsed["contaminated_placeholders"]
    else:
        parsed = parse_skeleton_response(response_text)
        doc.skeleton_text = parsed["skeleton_text"]
        doc.placeholder_meta = parsed["placeholder_meta"]
        doc.bow_values = parsed["bow_values"]
        doc.parse_ok = parsed["parse_ok"]

    status = "OK" if doc.parse_ok else "FAIL"
    contam = " CONTAMINATED!" if doc.placeholder_contamination else ""
    print(
        f"    -> {doc.elapsed_s:.1f}s  parse={status}  "
        f"response={doc.response_chars} chars{contam}",
        flush=True,
    )

    return doc


def run_llm_gen(config: LlmGenConfig) -> Dict[str, Any]:
    """Run the full LLM generation pipeline.

    Returns::

        {
            "run_dir": str,
            "skeleton_run_dir": str | None,
            "ready_jsonl_path": str | None,
            "summary": {...},
        }
    """
    source_dir = _resolve_source_dir(config)
    output_base = Path(config.output_dir)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output_base / f"llm_gen_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    client = LLMClient()
    corpora = list(config.corpora)
    active_modes = [(m, c) for m, c in config.mode_counts if c > 0]

    all_docs: List[GeneratedDoc] = []
    skeleton_records: List = []
    ready_rows: List[Dict[str, Any]] = []

    total_docs = sum(c for _, c in active_modes) * len(corpora)
    mode_summary = ", ".join(f"{m}={c}" for m, c in active_modes)
    print(
        f"LLM Generation: {len(corpora)} corpora x {len(active_modes)} modes "
        f"({mode_summary}) = {total_docs} docs",
        flush=True,
    )

    for corpus in corpora:
        for mode, count in active_modes:
            strategy = _effective_strategy(mode, config.ready_strategy)
            examples = load_few_shot_examples(
                source_dir,
                corpus,
                mode,
                strategy=strategy,
                max_docs=config.max_few_shot,
                seed=config.seed,
            )
            if not examples:
                print(
                    f"  WARNING: no few-shot examples for {corpus}/{mode}, skipping",
                    flush=True,
                )
                continue

            for doc_idx in range(count):
                doc = generate_single(
                    client=client,
                    model=config.model,
                    mode=mode,
                    corpus=corpus,
                    doc_index=doc_idx,
                    examples=examples,
                    strategy=strategy,
                )
                all_docs.append(doc)

                if not doc.parse_ok:
                    continue

                if _is_ready_mode(mode):
                    row = ready_to_jsonl_row(
                        doc,
                        sample_id=len(ready_rows),
                        corpus_name=corpus,
                    )
                    ready_rows.append(row)
                else:
                    doc_id = f"{mode}_d{doc_idx}"
                    record = skeleton_to_record(
                        doc, doc_id=doc_id, corpus_name=corpus,
                    )
                    skeleton_records.append(record)

    # Write skeleton outputs in Block 2-compatible format
    skeleton_run_dir: Optional[str] = None
    if skeleton_records:
        skel_dir = run_dir / "skeletons"
        write_skeletons_to_disk(skeleton_records, skel_dir)
        skeleton_run_dir = str(skel_dir)

    # Write ready-to-use JSONL
    ready_jsonl_path: Optional[str] = None
    if ready_rows:
        jsonl_path = run_dir / "ready_dataset.jsonl"
        lines = [json.dumps(row, ensure_ascii=False) for row in ready_rows]
        jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        ready_jsonl_path = str(jsonl_path)

    # Write raw trial data for inspection
    trials_dir = run_dir / "trials"
    trials_dir.mkdir(exist_ok=True)
    for i, doc in enumerate(all_docs):
        trial_path = trials_dir / f"trial_{i:03d}_{doc.corpus}_{doc.mode}.json"
        trial_data = {
            "mode": doc.mode,
            "model": doc.model,
            "corpus": doc.corpus,
            "doc_index": doc.doc_index,
            "strategy": doc.strategy,
            "elapsed_s": doc.elapsed_s,
            "prompt_chars": doc.prompt_chars,
            "response_chars": doc.response_chars,
            "parse_ok": doc.parse_ok,
            "placeholder_contamination": doc.placeholder_contamination,
            "notes": doc.notes,
        }
        trial_path.write_text(
            json.dumps(trial_data, ensure_ascii=False, indent=2), encoding="utf-8",
        )

    # Summary
    total = len(all_docs)
    parsed = sum(1 for d in all_docs if d.parse_ok)
    contaminated = sum(1 for d in all_docs if d.placeholder_contamination)
    summary = {
        "total_trials": total,
        "parsed_ok": parsed,
        "parse_rate": round(parsed / total * 100, 1) if total else 0.0,
        "contaminated": contaminated,
        "skeletons_generated": len(skeleton_records),
        "ready_rows_generated": len(ready_rows),
        "model": config.model,
        "mode_counts": dict(active_modes),
        "corpora": corpora,
        "ready_strategy": config.ready_strategy,
    }

    manifest = {
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "timestamp": timestamp,
        "config": {
            "corpora": corpora,
            "mode_counts": dict(active_modes),
            "model": config.model,
            "ready_strategy": config.ready_strategy,
            "max_few_shot": config.max_few_shot,
            "source_data_dir": str(source_dir),
        },
        "summary": summary,
    }
    (run_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8",
    )

    print(f"\nDone. {parsed}/{total} parsed ({summary['parse_rate']}%)")
    print(f"  Skeletons: {len(skeleton_records)}  |  Ready rows: {len(ready_rows)}")
    print(f"  Output: {run_dir}")

    return {
        "run_dir": str(run_dir),
        "skeleton_run_dir": skeleton_run_dir,
        "ready_jsonl_path": ready_jsonl_path,
        "summary": summary,
    }
