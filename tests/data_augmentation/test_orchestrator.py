from __future__ import annotations

import json
import zipfile
from pathlib import Path

from pipeline.core.job_store import JobStatus, JobStore, SupervisionState
from pipeline.data_augmentation.llm_gen.few_shot import load_few_shot_examples
from pipeline.data_augmentation.orchestrator import OrchestratorConfig, run_all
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


def _sample_row(markdown_path: Path, current_truth: dict) -> dict:
    return {
        "row_type": "raw_real_document",
        "row_schema_version": "raw_dataset_row.v1",
        "document": {
            "document_id": "doc-001",
            "job_id": "job-001",
            "source_file_name": "doc_001.pdf",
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
            "current_canonical_truth": current_truth,
        },
        "supervision": {
            "current_supervision_state": SupervisionState.HUMAN_CORRECTED.value,
            "initial_outcome_bucket": "INITIALLY_WRONG",
            "augmentation_eligible": True,
            "latest_event": None,
        },
        "timestamps": {
            "document_created_at": "2026-04-06T00:00:00+00:00",
            "extraction_completed_at": "2026-04-06T00:01:00+00:00",
        },
    }


def _create_completed_seed_job(store: JobStore, tmp_path: Path) -> tuple[str, dict]:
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
        reason_code="orchestrator_test",
    )
    return job_id, gt_fixture


def _prepare_single_raw_gt(tmp_path: Path) -> tuple[Path, Path]:
    raw_dir = tmp_path / "raw"
    gt_dir = tmp_path / "gt"
    raw_dir.mkdir()
    gt_dir.mkdir()
    (raw_dir / "doc_001.md").write_text(
        (FIXTURES / "raw" / "doc_001.md").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (gt_dir / "doc_001.json").write_text(
        (FIXTURES / "gt" / "doc_001.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    return raw_dir, gt_dir


def test_run_all_accepts_db_path(tmp_path):
    db_path = tmp_path / "bridge.db"
    artifacts_root = tmp_path / "artifacts"
    store = JobStore(db_path=str(db_path), artifacts_root=str(artifacts_root))
    _create_completed_seed_job(store, tmp_path)

    output_dir = tmp_path / "out"
    result = run_all(
        OrchestratorConfig(
            db_path=str(db_path),
            artifacts_root=str(artifacts_root),
            corpus="logistics",
            enable_llm_gen=False,
            no_llm=True,
            chunk_chars=1234,
            block2_max_docs_per_corpus=1,
            samples_per_skeleton=2,
            render_surface_forms=False,
            no_cache=True,
            output_dir=str(output_dir),
        )
    )

    assert result["input_source"]["mode"] == "db"
    assert result["input_source"]["prepared_count"] == 1
    assert result["block3"]["summary"]["dataset_rows"] == 2
    llm_source = Path(result["llm_source_dir"])
    assert (llm_source / "logistics" / "doc_001_og.md").is_file()
    assert (llm_source / "logistics" / "doc_001.md").is_file()

    block2_manifest = json.loads(
        (Path(result["block2"]["run_dir"]) / "run_manifest.json").read_text(encoding="utf-8")
    )
    block3_manifest = json.loads(
        (Path(result["block3"]["run_dir"]) / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert Path(result["block2"]["run_dir"]).is_dir()
    assert block3_manifest["config"]["render_surface_forms"] is False
    assert block3_manifest["config"]["cache_enabled"] is False


def test_run_all_accepts_bundle_path(tmp_path):
    raw_fixture = FIXTURES / "raw" / "doc_001.md"
    gt_fixture = json.loads((FIXTURES / "gt" / "doc_001.json").read_text(encoding="utf-8"))
    bundle_path = tmp_path / "bundle.zip"
    _write_bundle(
        bundle_path,
        {
            "snapshot_id": "snap-001",
            "filters": {"augmentation_eligible_only": True},
        },
        [_sample_row(raw_fixture, gt_fixture)],
    )

    result = run_all(
        OrchestratorConfig(
            bundle_path=str(bundle_path),
            corpus="logistics",
            enable_llm_gen=False,
            no_llm=True,
            samples_per_skeleton=2,
            output_dir=str(tmp_path / "out"),
        )
    )

    assert result["input_source"]["mode"] == "bundle"
    assert result["block3"]["summary"]["dataset_rows"] == 2


def test_run_all_interleaves_llm_skeletons_and_preserves_provenance(tmp_path, monkeypatch):
    raw_dir, gt_dir = _prepare_single_raw_gt(tmp_path)
    calls: list[str] = []

    def fake_chat_with_model(self, model_name: str, prompt: str):
        calls.append(prompt)
        if "COMPLETELY DIFFERENT type of business document" in prompt:
            response = """---SKELETON---
Certificate: {{issuer}}
Issued: {{issued_on}}
Amount: {{amount}}
---META---
{"issuer": {"value_type": "organization", "description": "issuing company"}, "issued_on": {"value_type": "date", "description": "issue date"}, "amount": {"value_type": "numeric", "description": "total amount"}}
---BOW---
{"issuer": ["Nova Cert SA", "Atlas Cert SA", "Rif Cert SA"], "issued_on": ["2026-01-02", "2026-02-03", "2026-03-04"], "amount": ["1200", "1300", "1400"]}"""
            return response, type("Meta", (), {"elapsed_s": 0.1, "prompt_chars": len(prompt), "response_chars": len(response)})()
        if "Output THREE sections separated by delimiters" in prompt:
            response = """---SKELETON---
Sender: {{sender}}
Ship date: {{ship_date}}
Quantity: {{quantity}}
---META---
{"sender": {"value_type": "organization", "description": "sender name"}, "ship_date": {"value_type": "date", "description": "shipment date"}, "quantity": {"value_type": "numeric", "description": "quantity shipped"}}
---BOW---
{"sender": ["Alu Maroc SA", "Casametal SA", "Rabat Profil SA"], "ship_date": ["2026-01-11", "2026-01-12", "2026-01-13"], "quantity": ["10", "20", "30"]}"""
            return response, type("Meta", (), {"elapsed_s": 0.1, "prompt_chars": len(prompt), "response_chars": len(response)})()
        if "Only return the JSON array." in prompt:
            response = '["Atlas One", "Atlas Two", "Atlas Three"]'
            return response, type("Meta", (), {"elapsed_s": 0.1, "prompt_chars": len(prompt), "response_chars": len(response)})()
        raise AssertionError(f"Unexpected LLM prompt during test: {prompt[:120]}")

    monkeypatch.setattr(
        "pipeline.data_augmentation.llm_client.LLMClient.chat_with_model",
        fake_chat_with_model,
    )

    result = run_all(
        OrchestratorConfig(
            raw_dir=str(raw_dir),
            gt_dir=str(gt_dir),
            corpus="test",
            disable_cloud_review=True,
            ready_similar_count=0,
            ready_novel_count=0,
            skeleton_similar_count=1,
            skeleton_novel_count=1,
            max_few_shot=1,
            samples_per_skeleton=2,
            output_dir=str(tmp_path / "out"),
        )
    )

    assert len(calls) >= 2
    llm_manifest = json.loads(
        (Path(result["llm_gen"]["run_dir"]) / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert "experiments\\data_augmentation\\datasets\\source" not in llm_manifest["config"]["source_data_dir"]
    assert Path(result["llm_source_dir"]).is_dir()

    dataset_path = Path(result["block3"]["run_dir"]) / "dataset.jsonl"
    rows = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 6

    by_source: dict[str, int] = {}
    by_template: dict[str, int] = {}
    for row in rows:
        meta = row["_meta"]
        by_source[meta["skeleton_source"]] = by_source.get(meta["skeleton_source"], 0) + 1
        by_template[meta["template"]] = by_template.get(meta["template"], 0) + 1

    assert by_source == {"block2": 2, "llm_gen": 4}
    assert by_template == {
        "test/doc_001": 2,
        "test/mode2_similar_skeleton_d0": 2,
        "test/mode4_novel_skeleton_d0": 2,
    }
    block3_root = Path(result["block3"]["run_dir"]) / "test"
    assert (block3_root / "mode2_similar_skeleton_d0_llm_gen").is_dir()
    assert (block3_root / "mode4_novel_skeleton_d0_llm_gen").is_dir()


def test_load_few_shot_examples_seed_is_deterministic(tmp_path):
    corpus_dir = tmp_path / "seeded"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(1, 7):
        (corpus_dir / f"{idx}.md").write_text(f"template {idx}", encoding="utf-8")
        (corpus_dir / f"{idx}_og.md").write_text(f"original {idx}", encoding="utf-8")
        (corpus_dir / f"{idx}.json").write_text(json.dumps({"id": idx}), encoding="utf-8")

    seeded_a = load_few_shot_examples(
        tmp_path,
        "seeded",
        "mode2_similar_skeleton",
        max_docs=3,
        seed=42,
    )
    seeded_b = load_few_shot_examples(
        tmp_path,
        "seeded",
        "mode2_similar_skeleton",
        max_docs=3,
        seed=42,
    )
    unseeded = load_few_shot_examples(
        tmp_path,
        "seeded",
        "mode2_similar_skeleton",
        max_docs=3,
        seed=None,
    )

    assert [item["doc_id"] for item in seeded_a] == [item["doc_id"] for item in seeded_b]
    assert [item["doc_id"] for item in seeded_a] != [item["doc_id"] for item in unseeded]
