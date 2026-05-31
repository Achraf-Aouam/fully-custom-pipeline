from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from pipeline.core.job_store import JobStatus, JobStore, SupervisionState
from pipeline.data_augmentation.block1.__main__ import discover_samples
from pipeline.data_augmentation.block1.pipeline import dump_json, process_corpus
from pipeline.data_augmentation.block2.__main__ import load_block1_records
from pipeline.data_augmentation.block2.contracts import Block2Config
from pipeline.data_augmentation.block2.pipeline import run_block2
from pipeline.data_augmentation.block3.contracts import Block3Config
from pipeline.data_augmentation.block3.pipeline import run_block3
from pipeline.data_augmentation.prepare_seeds import prepare_seeds_from_bundle
from pipeline.stages.key_info_extractor import KIEResult


FIXTURES = Path(__file__).parent / "fixtures"


def _write_bundle(bundle_path: Path, manifest: dict, rows: list[dict]) -> None:
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "manifest.json",
            json.dumps(manifest, indent=2, ensure_ascii=False),
        )
        archive.writestr(
            "rows.jsonl",
            "\n".join(json.dumps(row, ensure_ascii=False) for row in rows),
        )


def _sample_row(
    markdown_path: Path,
    *,
    source_file_name: str = "doc_001.pdf",
    current_truth: dict | None = None,
    state: str = SupervisionState.HUMAN_CORRECTED.value,
) -> dict:
    return {
        "row_type": "raw_real_document",
        "row_schema_version": "raw_dataset_row.v1",
        "document": {
            "document_id": "doc-001",
            "job_id": "job-001",
            "source_file_name": source_file_name,
            "source_media_type": "application/pdf",
            "source_sha256": "sha-source",
        },
        "artifacts": {
            "source_file": {
                "artifact_id": "src-artifact",
                "storage_uri": markdown_path.as_uri(),
                "sha256": "sha-src",
            },
            "document_markdown": {
                "artifact_id": "md-artifact",
                "storage_uri": markdown_path.as_uri(),
                "sha256": "sha-md",
            },
            "raw_llm_response": None,
            "token_logprobs": None,
        },
        "extraction": {
            "extraction_run_id": "run-001",
            "provider": "llamacpp",
            "model_name": "test-model",
            "model_version": None,
            "confidence_score": 91.0,
            "confidence_label": "correct",
            "original_llm_output": {"field": "raw"},
            "current_canonical_truth": current_truth if current_truth is not None else {"field": "fixed"},
        },
        "supervision": {
            "current_supervision_state": state,
            "initial_outcome_bucket": "INITIALLY_WRONG",
            "augmentation_eligible": True,
            "latest_event": None,
        },
        "timestamps": {
            "document_created_at": "2026-04-06T00:00:00+00:00",
            "extraction_completed_at": "2026-04-06T00:01:00+00:00",
        },
    }


def test_prepare_seeds_from_bundle_writes_outputs(tmp_path):
    markdown_path = tmp_path / "doc_001.md"
    markdown_path.write_text("hello world", encoding="utf-8")
    bundle_path = tmp_path / "bundle.zip"
    _write_bundle(
        bundle_path,
        {
            "snapshot_id": "snap-001",
            "filters": {"augmentation_eligible_only": True},
        },
        [_sample_row(markdown_path)],
    )

    output_dir = tmp_path / "prepared"
    summary = prepare_seeds_from_bundle(bundle_path, output_dir, corpus_name="logistics")

    assert summary["prepared_count"] == 1
    assert summary["seed_ids"] == ["doc_001_doc001"]
    assert (output_dir / "raw" / "doc_001_doc001.md").read_text(encoding="utf-8") == "hello world"
    assert json.loads((output_dir / "gt" / "doc_001_doc001.json").read_text(encoding="utf-8")) == {
        "field": "fixed"
    }
    seed_manifest = json.loads((output_dir / "seed_manifest.json").read_text(encoding="utf-8"))
    assert seed_manifest["corpus_name"] == "logistics"
    assert seed_manifest["rows"][0]["current_supervision_state"] == SupervisionState.HUMAN_CORRECTED.value


def test_prepare_seeds_from_bundle_rejects_duplicate_seed_ids(tmp_path):
    markdown_path = tmp_path / "doc_001.md"
    markdown_path.write_text("hello world", encoding="utf-8")
    bundle_path = tmp_path / "bundle.zip"
    _write_bundle(
        bundle_path,
        {
            "snapshot_id": "snap-001",
            "filters": {"augmentation_eligible_only": True},
        },
        [
            _sample_row(markdown_path, source_file_name="1.pdf"),
            _sample_row(markdown_path, source_file_name="1.png"),
        ],
    )

    with pytest.raises(ValueError, match="Duplicate seed id"):
        prepare_seeds_from_bundle(bundle_path, tmp_path / "prepared")


def test_prepare_seeds_from_bundle_rejects_missing_markdown_or_empty_truth(tmp_path):
    markdown_path = tmp_path / "missing.md"
    bundle_path = tmp_path / "bundle.zip"
    _write_bundle(
        bundle_path,
        {
            "snapshot_id": "snap-001",
            "filters": {"augmentation_eligible_only": True},
        },
        [_sample_row(markdown_path)],
    )

    with pytest.raises(ValueError, match="does not exist"):
        prepare_seeds_from_bundle(bundle_path, tmp_path / "prepared_missing_md")

    real_markdown = tmp_path / "doc_001.md"
    real_markdown.write_text("hello world", encoding="utf-8")
    _write_bundle(
        bundle_path,
        {
            "snapshot_id": "snap-002",
            "filters": {"augmentation_eligible_only": True},
        },
        [_sample_row(real_markdown, current_truth={})],
    )
    with pytest.raises(ValueError, match="non-empty extraction.current_canonical_truth"):
        prepare_seeds_from_bundle(bundle_path, tmp_path / "prepared_empty_gt")


def test_raw_export_prepare_seeds_bridge_runs_block123(tmp_path):
    store = JobStore(
        db_path=str(tmp_path / "bridge.db"),
        artifacts_root=str(tmp_path / "artifacts"),
    )
    raw_fixture = FIXTURES / "raw" / "doc_001.md"
    gt_fixture = json.loads((FIXTURES / "gt" / "doc_001.json").read_text(encoding="utf-8"))
    input_file = tmp_path / "doc_001.pdf"
    input_file.write_bytes(b"pdf")
    output_dir = tmp_path / "job_out"
    output_dir.mkdir(parents=True, exist_ok=True)

    job_id = store.create_job(
        input_path=str(input_file),
        output_dir=str(output_dir),
        kie_config={"system_prompt": "extract"},
    )
    store.update_status(job_id, JobStatus.PROCESSING)
    store.register_markdown_artifact(job_id, str(raw_fixture))
    store.register_extraction_success(
        job_id=job_id,
        kie_result=KIEResult(
            key_info={"field": "raw"},
            system_prompt="sys",
            full_user_prompt="prompt",
            raw_llm_response={"choices": []},
            confidence_score=80.0,
            confidence_label="correct",
        ),
        kie_config={
            "system_prompt": "extract",
            "llm_provider": "llamacpp",
            "key_info_llm_model": "test-model",
        },
    )
    store.update_status(job_id, JobStatus.COMPLETED)
    store.create_supervision_event(
        job_id=job_id,
        applied_state=SupervisionState.HUMAN_CORRECTED,
        actor_type="human",
        actor_id="reviewer",
        correction_payload=gt_fixture,
        reason_code="bridge_test",
    )

    snapshot = store.create_raw_export_snapshot(
        filters={
            "completed_only": True,
            "include_unreviewed": False,
            "include_augmented": False,
            "augmentation_eligible_only": True,
        },
        created_by="pytest",
    )
    bundle_path = store.get_export_bundle_path(snapshot["snapshot_id"])
    assert bundle_path is not None and bundle_path.is_file()

    prepared_dir = tmp_path / "prepared"
    prepare_summary = prepare_seeds_from_bundle(bundle_path, prepared_dir, corpus_name="logistics")
    assert len(prepare_summary["seed_ids"]) == 1
    assert prepare_summary["seed_ids"][0].startswith("doc_001_")

    block1_output = tmp_path / "block1"
    samples = discover_samples(
        prepared_dir / "raw",
        prepared_dir / "gt",
        corpus_name="logistics",
    )
    results, summary = process_corpus(samples, output_dir=block1_output)
    dump_json(
        block1_output / "block1_results.json",
        {
            "corpus": "logistics",
            "results": results,
            "summary": summary,
        },
    )
    assert summary["gt_keys_matched"] > 0

    records_by_corpus = load_block1_records(block1_output / "block1_results.json")
    block2_result = run_block2(
        Block2Config(
            corpora=("logistics",),
            no_llm=True,
            use_cloud_review=False,
            use_structured_extra_sweep=True,
            use_local_extra_inference=False,
            output_dir=str(tmp_path / "block2"),
        ),
        records_by_corpus,
    )

    block3_result = run_block3(
        Block3Config(
            corpora=("logistics",),
            block2_run_dir=str(block2_result["run_dir"]),
            samples_per_skeleton=2,
            no_llm=True,
            cache_enabled=False,
            seed=42,
            output_dir=str(tmp_path / "block3"),
        )
    )

    assert block3_result["summary"]["dataset_rows"] > 0
    for corpus_results in block3_result["results"].values():
        for doc_result in corpus_results:
            source_label = f"{doc_result['doc_id']}_{doc_result['skeleton_source']}"
            doc_dir = Path(block3_result["run_dir"]) / "logistics" / source_label
            for idx in range(doc_result["total_samples"]):
                meta = json.loads(
                    (doc_dir / f"sample_{idx}_meta.json").read_text(encoding="utf-8")
                )
                if not meta.get("quarantined"):
                    filled_text = (doc_dir / f"sample_{idx}_filled.md").read_text(
                        encoding="utf-8"
                    )
                    assert "{{" not in filled_text
