from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from pipeline.data_augmentation.block1.contracts import SamplePaths
from pipeline.data_augmentation.block1.pipeline import dump_json, process_corpus
from pipeline.data_augmentation.block2.__main__ import load_block1_records
from pipeline.data_augmentation.block2.contracts import Block2Config
from pipeline.data_augmentation.block2.pipeline import run_block2
from pipeline.data_augmentation.block3.contracts import (
    Block3Config,
    FactorySpec,
    GenerationTier,
    PlaceholderEntry,
    SkeletonRecord,
)
from pipeline.data_augmentation.block3.filler import fill_template
from pipeline.data_augmentation.block3.pipeline import run_block3


FIXTURES = Path(__file__).parent / "fixtures"


def _build_block2_run(tmp_path: Path) -> Path:
    sample = SamplePaths(
        doc_id="doc_001",
        raw_path=FIXTURES / "raw" / "doc_001.md",
        gt_path=FIXTURES / "gt" / "doc_001.json",
        template_path=FIXTURES / "templates" / "doc_001.md",
        corpus_name="test",
    )
    block1_dir = tmp_path / "block1"
    results, summary = process_corpus([sample], output_dir=block1_dir)
    dump_json(
        block1_dir / "block1_results.json",
        {"corpus": "test", "results": results, "summary": summary},
    )
    records_by_corpus = load_block1_records(block1_dir / "block1_results.json")
    block2 = run_block2(
        Block2Config(
            corpora=("test",),
            no_llm=True,
            use_cloud_review=False,
            use_structured_extra_sweep=True,
            output_dir=str(tmp_path / "block2"),
        ),
        records_by_corpus,
    )
    return Path(block2["run_dir"])


def test_block3_resume_skips_completed_docs(tmp_path: Path) -> None:
    block2_run_dir = _build_block2_run(tmp_path)
    first = run_block3(
        Block3Config(
            corpora=("test",),
            block2_run_dir=str(block2_run_dir),
            samples_per_skeleton=2,
            no_llm=True,
            cache_enabled=False,
            output_dir=str(tmp_path / "block3"),
        )
    )
    run_dir = Path(first["run_dir"])
    doc_result = run_dir / "test" / "doc_001_block2" / "result.json"
    assert doc_result.is_file()
    before_mtime = doc_result.stat().st_mtime_ns

    time.sleep(0.05)

    resumed = run_block3(
        Block3Config(
            corpora=("test",),
            block2_run_dir=str(block2_run_dir),
            samples_per_skeleton=2,
            no_llm=True,
            cache_enabled=False,
            output_dir=str(tmp_path / "block3"),
            resume_run_dir=str(run_dir),
        )
    )
    after_mtime = doc_result.stat().st_mtime_ns

    assert resumed["run_dir"] == str(run_dir)
    assert before_mtime == after_mtime
    assert resumed["summary"]["dataset_rows"] == first["summary"]["dataset_rows"]
    run_state = json.loads((run_dir / "run_state.json").read_text(encoding="utf-8"))
    assert run_state["completed_doc_count"] == 1


def test_block3_summary_includes_quality_metrics(tmp_path: Path) -> None:
    block2_run_dir = _build_block2_run(tmp_path)
    result = run_block3(
        Block3Config(
            corpora=("test",),
            block2_run_dir=str(block2_run_dir),
            samples_per_skeleton=3,
            no_llm=True,
            cache_enabled=False,
            render_surface_forms=True,
            per_occurrence_variation=True,
            output_dir=str(tmp_path / "block3"),
        )
    )
    corpus_summary = result["summary"]["corpus_summaries"]["test"]
    assert "valid_sample_rate_pct" in corpus_summary
    assert "fallback_rate_pct" in corpus_summary
    assert "non_canonical_variation_rate_pct" in corpus_summary
    assert "llm_usage" in corpus_summary


def test_fill_template_per_occurrence_variation_keeps_gt_aligned() -> None:
    skeleton = SkeletonRecord(
        doc_id="doc_repeat",
        corpus_name="test",
        skeleton_source="block2",
        template_text="Sender: {{sender}}\nFooter: {{sender}}\nCode: {{code_client}} / {{code_client}}",
        placeholder_map={},
        gt_placeholders={
            "sender": PlaceholderEntry(
                name="sender",
                source="gt",
                value_type="organization",
                description="Sender organization",
                consistent=True,
                confidence=1.0,
                occurrences=2,
                is_gt=True,
            ),
            "code_client": PlaceholderEntry(
                name="code_client",
                source="gt",
                value_type="organization",
                description="Client code",
                consistent=True,
                confidence=1.0,
                occurrences=2,
                is_gt=True,
            ),
        },
    )
    factories = {
        "sender": FactorySpec(
            placeholder_name="sender",
            tier=GenerationTier.BAG_OF_WORDS,
            value_type="organization",
            values=["groupe ocp sarl", "banque populaire sa"],
        ),
        "code_client": FactorySpec(
            placeholder_name="code_client",
            tier=GenerationTier.BAG_OF_WORDS,
            value_type="organization",
            values=["rabat textile manufacturing sarl", "atlas tourisme sa"],
        ),
    }

    filled = fill_template(
        skeleton,
        factories,
        sample_id=9,
        render_surface_forms=False,
        per_occurrence_variation=True,
    )

    sender = filled.gt_json["sender"]
    code_client = filled.gt_json["code_client"]
    assert filled.filled_text.count(sender) == 2
    assert filled.filled_text.count(code_client) == 2
    assert "{{" not in filled.filled_text
    assert not filled.meta.get("quarantined")


@pytest.mark.skipif(os.getenv("RUN_LIVE_LLM_TESTS") != "1", reason="manual live-LLM smoke test")
def test_live_llm_subset_smoke(tmp_path: Path) -> None:
    from experiments.data_augmentation.run_ws2_experiments import (
        VariantSpec,
        load_subset_manifest,
        run_variant,
    )

    manifest = load_subset_manifest(
        Path("experiments/data_augmentation/ws2_subset_manifest.json")
    )
    trimmed = {
        "version": manifest["version"],
        "reference_sets": manifest.get("reference_sets", {}),
        "corpora": {
            corpus: [entries[0]]
            for corpus, entries in manifest["corpora"].items()
        },
    }
    summary = run_variant(
        trimmed,
        VariantSpec(
            name="live_smoke",
            description="One-doc-per-corpus live smoke test.",
            block1={},
            block2={},
            block3={"samples_per_skeleton": 1},
        ),
        output_root=tmp_path / "live_smoke",
    )
    assert set(summary["block3"]["corpus_summaries"]) == {"order", "invoice", "vehicle"}
