from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pipeline.data_augmentation.block2.contracts import (
    Block1Record,
    Block2Config,
    ReplacementRecord,
    SemanticReviewOutput,
)
from pipeline.data_augmentation.block2.obfuscation import (
    obfuscate_gt_values,
    json_value_to_text,
)
from pipeline.data_augmentation.block2.structured_extras import (
    infer_structured_extra_placeholders,
    apply_structured_extra_placeholders,
)
from pipeline.data_augmentation.block2.semantic_review import (
    run_semantic_review,
    apply_semantic_review,
)
from pipeline.data_augmentation.block2.placeholder_map import (
    build_placeholder_map,
    extract_placeholder_names,
)
from pipeline.data_augmentation.llm_client import LLMClient
from pipeline.data_augmentation.prompt_utils import collect_prompt_versions


def _dump_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _dump_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _prompt_files(prompts_dir: Path) -> Dict[str, Path]:
    return {
        "missing_gt": prompts_dir / "missing_gt_prompt.txt",
        "local_ner": prompts_dir / "local_ner_prompt.txt",
        "semantic_review": prompts_dir / "semantic_review_prompt.txt",
    }


def _extract_existing_gt_records(
    template_text: str,
    gt: Dict[str, Any],
    block1_source: Dict[str, Any],
) -> List[ReplacementRecord]:
    """Build ReplacementRecords for GT placeholders already present in the Block 1 template."""
    import re
    placeholder_re = re.compile(r"\{\{([A-Za-z0-9_]+)\}\}")
    found_names = set(placeholder_re.findall(template_text))
    gt_key_set = set(gt.keys())
    records: List[ReplacementRecord] = []

    # Get decision info from the Block 1 source record
    decisions_by_key: Dict[str, Dict[str, Any]] = {}
    for d in block1_source.get("decisions", []):
        decisions_by_key[d["key"]] = d

    for key in sorted(found_names & gt_key_set):
        raw_value = gt.get(key)
        canonical = json_value_to_text(raw_value) if raw_value is not None else ""
        decision = decisions_by_key.get(key, {})
        chosen = decision.get("chosen_candidate", {}) or {}
        records.append(
            ReplacementRecord(
                key=key,
                placeholder=f"{{{{{key}}}}}",
                canonical_value=canonical,
                matched_text=chosen.get("matched_text", canonical),
                strategy=chosen.get("strategy", "block1_inherited"),
                confidence=chosen.get("score", 1.0),
                positions=[],
                source_step="block1",
            )
        )
    return records


def _semantic_review_consistency_reason(
    template_text: str,
    review: SemanticReviewOutput,
    *,
    gt_keys: Sequence[str],
) -> Optional[str]:
    if not review.renames:
        return None

    gt_key_set = {key.casefold() for key in gt_keys}
    existing_names = set(extract_placeholder_names(template_text))
    target_to_sources: Dict[str, List[str]] = {}

    for old_name, new_name in review.renames.items():
        if old_name.casefold() in gt_key_set:
            continue
        target_to_sources.setdefault(new_name, []).append(old_name)

    duplicate_targets = {
        target: sources
        for target, sources in target_to_sources.items()
        if len(set(sources)) > 1
    }
    if duplicate_targets:
        return (
            "semantic_review_target_collision:"
            + ",".join(sorted(duplicate_targets))
        )

    for old_name, new_name in review.renames.items():
        if old_name.casefold() in gt_key_set:
            continue
        if new_name in existing_names and new_name not in review.renames:
            return f"semantic_review_name_collision:{old_name}->{new_name}"

    return None


def process_document(
    record: Block1Record,
    *,
    config: Block2Config,
    client: Optional[LLMClient],
    prompts_dir: Path,
    doc_output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    gt = record.gt
    gt_keys = list(gt.keys())

    # Step 1: Start from Block 1 template
    template_v1 = record.block1_template_text

    # Collect GT records already matched by Block 1
    gt_records: List[ReplacementRecord] = _extract_existing_gt_records(
        template_v1, gt, record.source_record,
    )

    # Step 2: Obfuscation -re-match any missing GT values
    if record.block1_unmatched_keys:
        print(
            f"         step2: recovering {len(record.block1_unmatched_keys)} unmatched keys",
            flush=True,
        )
    obf = obfuscate_gt_values(
        record.raw_text, gt, target_keys=record.block1_unmatched_keys,
    )
    template_v2 = template_v1
    recovered_count = 0
    for rec in obf.records:
        # Apply recovered GT matches into template
        template_v2 = template_v2.replace(rec.matched_text, rec.placeholder, 1)
        recovered_count += 1
    gt_records.extend(obf.records)

    # Step 3: Structured extras
    extra_records: List[ReplacementRecord] = []
    extra_details: List[Dict[str, Any]] = []
    template_v3 = template_v2

    if config.use_structured_extra_sweep:
        inferences, extra_meta = infer_structured_extra_placeholders(
            template_v2, gt_keys=gt_keys,
        )
        template_v3, new_records, new_details = apply_structured_extra_placeholders(
            template_v2, inferences, source_step="step03_structured",
        )
        extra_records.extend(new_records)
        extra_details.extend(new_details)

    # Step 4: Cloud semantic review
    review: Optional[SemanticReviewOutput] = None
    template_v4 = template_v3
    review_applied = False
    review_reverted_for_consistency = False
    review_revert_reason: Optional[str] = None
    review_added_placeholder_count = 0

    if config.use_cloud_review and client and not config.no_llm:
        print("         step4: semantic review (LLM)...", flush=True)
        prompt_path = (
            Path(config.semantic_review_prompt_path)
            if config.semantic_review_prompt_path
            else prompts_dir / "semantic_review_prompt.txt"
        )
        review = run_semantic_review(
            template_v3,
            gt_keys=gt_keys,
            client=client,
            prompt_path=prompt_path,
            chunk_chars=config.chunk_chars,
            allow_extras=config.allow_review_extra_placeholders,
            max_workers=config.llm_max_workers,
        )
        candidate_template_v4 = apply_semantic_review(
            template_v3, review, gt_keys=gt_keys
        )
        if config.review_consistency_fallback:
            review_revert_reason = _semantic_review_consistency_reason(
                template_v3, review, gt_keys=gt_keys,
            )
        if review_revert_reason:
            review_reverted_for_consistency = True
            template_v4 = template_v3
        else:
            review_applied = candidate_template_v4 != template_v3
            template_v4 = candidate_template_v4
            review_added_placeholder_count = len(
                set(extract_placeholder_names(template_v4))
                - set(extract_placeholder_names(template_v3))
            )

    # Step 5: Build placeholder map
    pmap, placeholder_parity = build_placeholder_map(
        template_v4,
        gt=gt,
        gt_records=gt_records,
        extra_records=extra_records,
        extra_details=extra_details,
        review=review if review_applied else None,
        unmatched_keys=obf.unmatched_keys,
        sync_with_final_template=config.sync_placeholder_map_with_final_template,
    )

    # Compute metrics
    gt_non_null = sum(
        1 for v in gt.values() if v is not None and json_value_to_text(v) != ""
    )
    gt_matched = len(pmap.get("gt_placeholders", {}))
    gt_recall = round(gt_matched / gt_non_null * 100, 1) if gt_non_null else 0.0

    result = {
        "doc_id": record.doc_id,
        "corpus_name": record.corpus_name,
        "gt_non_null_total": gt_non_null,
        "gt_matched_count": gt_matched,
        "gt_recall_pct": gt_recall,
        "missing_gt_recovered_count": recovered_count,
        "extra_placeholder_count": len(extra_records),
        "review_rename_count": len(review.renames) if review else 0,
        "review_rules_count": len(review.global_rules) if review else 0,
        "review_applied": review_applied,
        "review_reverted_for_consistency": review_reverted_for_consistency,
        "review_revert_reason": review_revert_reason,
        "review_added_placeholder_count": review_added_placeholder_count,
        "review_renamed_placeholder_count": len(review.renames) if review else 0,
        "placeholder_parity": placeholder_parity,
        "template_placeholder_count": placeholder_parity["template_placeholder_count"],
        "mapped_placeholder_count": placeholder_parity["mapped_placeholder_count"],
        "missing_in_map": placeholder_parity["missing_in_map"],
        "missing_in_template": placeholder_parity["missing_in_template"],
        "synthesized_placeholder_count": len(
            placeholder_parity["synthesized_placeholder_names"]
        ),
        "template_v1": template_v1,
        "template_v2": template_v2,
        "template_v3": template_v3,
        "template_v4": template_v4,
        "placeholder_map": pmap,
    }

    if doc_output_dir:
        doc_output_dir.mkdir(parents=True, exist_ok=True)
        _dump_text(doc_output_dir / "template_v1.md", template_v1)
        _dump_text(doc_output_dir / "template_v2.md", template_v2)
        _dump_text(doc_output_dir / "template_v3.md", template_v3)
        _dump_text(doc_output_dir / "template_v4.md", template_v4)
        _dump_json(doc_output_dir / "placeholder_map.json", pmap)
        _dump_json(doc_output_dir / "result.json", result)

    return result


def process_corpus(
    records: Sequence[Block1Record],
    *,
    config: Block2Config,
    client: Optional[LLMClient],
    prompts_dir: Path,
    corpus_output_dir: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    total = len(records)

    def _process_one(i: int, record: Block1Record) -> Dict[str, Any]:
        print(f"  [{i}/{total}] {record.doc_id}", flush=True)
        doc_output = None
        if corpus_output_dir:
            doc_output = corpus_output_dir / record.doc_id
        result = process_document(
            record, config=config, client=client,
            prompts_dir=prompts_dir, doc_output_dir=doc_output,
        )
        print(
            f"  [{i}/{total}] {record.doc_id} -"
            f"GT recall {result['gt_recall_pct']}%"
            f"  extras={result['extra_placeholder_count']}"
            f"  review={'applied' if result['review_applied'] else 'skipped'}",
            flush=True,
        )
        return result

    effective_workers = min(config.llm_max_workers, total) if config.llm_max_workers > 1 else 1

    if effective_workers <= 1:
        for i, record in enumerate(records, 1):
            results.append(_process_one(i, record))
    else:
        with ThreadPoolExecutor(max_workers=effective_workers) as executor:
            future_to_idx = {
                executor.submit(_process_one, i, record): i
                for i, record in enumerate(records, 1)
            }
            indexed_results: List[Tuple[int, Dict[str, Any]]] = []
            for future in as_completed(future_to_idx):
                indexed_results.append((future_to_idx[future], future.result()))
            indexed_results.sort(key=lambda x: x[0])
            results = [r for _, r in indexed_results]

    gt_total = sum(r["gt_non_null_total"] for r in results)
    gt_matched = sum(r["gt_matched_count"] for r in results)
    summary = {
        "docs_processed": len(results),
        "gt_non_null_total": gt_total,
        "gt_matched_total": gt_matched,
        "gt_recall_pct": round(gt_matched / gt_total * 100, 1) if gt_total else 0.0,
        "avg_extra_placeholders": (
            round(sum(r["extra_placeholder_count"] for r in results) / len(results), 1)
            if results else 0.0
        ),
        "avg_missing_gt_recovered": (
            round(sum(r["missing_gt_recovered_count"] for r in results) / len(results), 1)
            if results else 0.0
        ),
        "review_applied_docs": sum(1 for r in results if r["review_applied"]),
        "review_reverted_docs": sum(
            1 for r in results if r["review_reverted_for_consistency"]
        ),
        "avg_template_placeholders": (
            round(sum(r["template_placeholder_count"] for r in results) / len(results), 1)
            if results else 0.0
        ),
        "avg_mapped_placeholders": (
            round(sum(r["mapped_placeholder_count"] for r in results) / len(results), 1)
            if results else 0.0
        ),
        "total_missing_in_map": sum(len(r["missing_in_map"]) for r in results),
        "total_missing_in_template": sum(len(r["missing_in_template"]) for r in results),
        "total_synthesized_placeholders": sum(
            r["synthesized_placeholder_count"] for r in results
        ),
    }

    if corpus_output_dir:
        _dump_json(corpus_output_dir / "corpus_summary.json", summary)

    return results, summary


def run_block2(
    config: Block2Config,
    records_by_corpus: Dict[str, Sequence[Block1Record]],
) -> Dict[str, Any]:
    prompts_dir = Path(__file__).parent / "prompts"
    output_dir = Path(config.output_dir)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output_dir / f"block2_{timestamp}"

    client: Optional[LLMClient] = None
    if not config.no_llm:
        client = LLMClient()

    all_results: Dict[str, List[Dict[str, Any]]] = {}
    all_summaries: Dict[str, Dict[str, Any]] = {}

    for corpus_name, records in records_by_corpus.items():
        print(f"\nCorpus: {corpus_name}  ({len(records)} docs)", flush=True)
        corpus_dir = run_dir / corpus_name
        results, summary = process_corpus(
            records, config=config, client=client,
            prompts_dir=prompts_dir, corpus_output_dir=corpus_dir,
        )
        print(
            f"  corpus done -GT recall {summary['gt_recall_pct']}%"
            f"  docs={summary['docs_processed']}",
            flush=True,
        )
        all_results[corpus_name] = results
        all_summaries[corpus_name] = summary

    prompt_files = _prompt_files(prompts_dir)
    prompt_versions = collect_prompt_versions(prompt_files)

    manifest = {
        "run_id": f"block2_{timestamp}",
        "run_dir": str(run_dir),
        "timestamp": timestamp,
        "config": {
            "corpora": list(config.corpora),
            "no_llm": config.no_llm,
            "use_cloud_review": config.use_cloud_review,
            "use_structured_extra_sweep": config.use_structured_extra_sweep,
            "sync_placeholder_map_with_final_template": (
                config.sync_placeholder_map_with_final_template
            ),
            "review_consistency_fallback": config.review_consistency_fallback,
            "chunk_chars": config.chunk_chars,
        },
        "prompt_versions": [pv.to_record() for pv in prompt_versions],
    }

    _dump_json(run_dir / "run_manifest.json", manifest)
    _dump_json(run_dir / "summary.json", {
        "corpus_summaries": all_summaries,
    })

    return {
        "manifest": manifest,
        "summary": all_summaries,
        "results": all_results,
        "run_dir": str(run_dir),
    }
