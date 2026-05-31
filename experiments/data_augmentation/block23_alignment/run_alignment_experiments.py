from __future__ import annotations

import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from pipeline.data_augmentation.block2.__main__ import load_block1_records
from pipeline.data_augmentation.block2.contracts import Block2Config
from pipeline.data_augmentation.block2.pipeline import run_block2
from pipeline.data_augmentation.block3.contracts import Block3Config
from pipeline.data_augmentation.block3.pipeline import run_block3


EXPERIMENT_ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = REPO_ROOT / "output" / "codex_eval" / "augmentation"
BLOCK1_RESULTS = OUTPUT_ROOT / "block1" / "block1_results.json"
BASELINE_BLOCK2 = OUTPUT_ROOT / "block2" / "block2_20260405T190716Z"
BASELINE_BLOCK3 = OUTPUT_ROOT / "block3" / "block3_20260405T190959Z"
PLACEHOLDER_RE = re.compile(r"\{\{([A-Za-z0-9_]+)\}\}")


def _extract_placeholders(text: str) -> list[str]:
    return PLACEHOLDER_RE.findall(text)


def _summarize_block3_run(run_dir: Path) -> Dict[str, Any]:
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    top_leftovers = Counter()
    quarantine_reasons = Counter()
    parity = []

    for meta_path in run_dir.glob("*/*/sample_*_meta.json"):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("quarantined"):
            quarantine_reasons[meta.get("quarantine_reason") or "unknown"] += 1
        for name in meta.get("unresolved_placeholders", []):
            top_leftovers[name] += 1

    for doc_dir in run_dir.glob("*/*"):
        if not doc_dir.is_dir():
            continue
        factories_path = doc_dir / "factories.json"
        tiers_path = doc_dir / "tier_assignments.json"
        if not factories_path.is_file() or not tiers_path.is_file():
            continue
        sample_path = doc_dir / "sample_0_filled.md"
        meta_path = doc_dir / "sample_0_meta.json"
        parity.append(
            {
                "doc": doc_dir.name,
                "factory_count": len(
                    json.loads(factories_path.read_text(encoding="utf-8"))
                ),
                "tier_count": len(
                    json.loads(tiers_path.read_text(encoding="utf-8"))
                ),
                "quarantine_reason": (
                    json.loads(meta_path.read_text(encoding="utf-8")).get("quarantine_reason")
                    if meta_path.is_file()
                    else None
                ),
                "remaining_placeholders": (
                    sorted(set(_extract_placeholders(sample_path.read_text(encoding="utf-8"))))
                    if sample_path.is_file()
                    else []
                ),
            }
        )

    return {
        **summary,
        "top_leftover_placeholders": top_leftovers.most_common(20),
        "quarantine_reasons": quarantine_reasons.most_common(20),
        "doc_details": parity,
    }


def _summarize_block2_run(run_dir: Path) -> Dict[str, Any]:
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    doc_rows = []
    for result_path in run_dir.glob("*/*/result.json"):
        data = json.loads(result_path.read_text(encoding="utf-8"))
        doc_rows.append(
            {
                "doc_id": data["doc_id"],
                "review_applied": data.get("review_applied"),
                "review_reverted_for_consistency": data.get("review_reverted_for_consistency"),
                "review_revert_reason": data.get("review_revert_reason"),
                "template_placeholder_count": data.get("template_placeholder_count"),
                "mapped_placeholder_count": data.get("mapped_placeholder_count"),
                "missing_in_map": data.get("missing_in_map", []),
                "missing_in_template": data.get("missing_in_template", []),
                "synthesized_placeholder_count": data.get("synthesized_placeholder_count"),
            }
        )
    return {
        **summary,
        "doc_details": doc_rows,
    }


def _run_variant(
    *,
    name: str,
    sync_placeholder_map_with_final_template: bool,
    review_consistency_fallback: bool,
    synthesize_missing_placeholders: bool,
    use_fallback_factories: bool,
) -> Dict[str, Any]:
    records_by_corpus = load_block1_records(BLOCK1_RESULTS, corpora=["order"])
    variant_root = EXPERIMENT_ROOT / "runs" / name
    block2_dir = variant_root / "block2"
    block3_dir = variant_root / "block3"

    block2_result = run_block2(
        Block2Config(
            corpora=("order",),
            block1_results_path=str(BLOCK1_RESULTS),
            no_llm=False,
            use_cloud_review=True,
            use_structured_extra_sweep=True,
            sync_placeholder_map_with_final_template=sync_placeholder_map_with_final_template,
            review_consistency_fallback=review_consistency_fallback,
            output_dir=str(block2_dir),
        ),
        records_by_corpus,
    )

    block3_result = run_block3(
        Block3Config(
            corpora=("order",),
            block2_run_dir=str(block2_result["run_dir"]),
            samples_per_skeleton=5,
            output_dir=str(block3_dir),
            no_llm=True,
            synthesize_missing_placeholders=synthesize_missing_placeholders,
            use_fallback_factories=use_fallback_factories,
        )
    )

    return {
        "variant": name,
        "block2_run_dir": block2_result["run_dir"],
        "block3_run_dir": block3_result["run_dir"],
        "block2_summary": _summarize_block2_run(Path(block2_result["run_dir"])),
        "block3_summary": _summarize_block3_run(Path(block3_result["run_dir"])),
    }


def main() -> None:
    EXPERIMENT_ROOT.mkdir(parents=True, exist_ok=True)
    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "baseline": {
            "block2_run_dir": str(BASELINE_BLOCK2),
            "block3_run_dir": str(BASELINE_BLOCK3),
            "block2_summary": _summarize_block2_run(BASELINE_BLOCK2),
            "block3_summary": _summarize_block3_run(BASELINE_BLOCK3),
        },
        "variant_a": _run_variant(
            name="variant_a_sync_only",
            sync_placeholder_map_with_final_template=True,
            review_consistency_fallback=False,
            synthesize_missing_placeholders=False,
            use_fallback_factories=False,
        ),
        "variant_b": _run_variant(
            name="variant_b_sync_plus_block3_guardrails",
            sync_placeholder_map_with_final_template=True,
            review_consistency_fallback=False,
            synthesize_missing_placeholders=True,
            use_fallback_factories=True,
        ),
        "variant_c": _run_variant(
            name="variant_c_sync_guardrails_review_fallback",
            sync_placeholder_map_with_final_template=True,
            review_consistency_fallback=True,
            synthesize_missing_placeholders=True,
            use_fallback_factories=True,
        ),
    }

    out_path = EXPERIMENT_ROOT / "alignment_experiment_results.json"
    out_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps({"results_path": str(out_path)}, indent=2))


if __name__ == "__main__":
    main()
