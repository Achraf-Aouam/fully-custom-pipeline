"""
Tests for the raw export CLI script built on the lineage snapshot service.
"""

from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import pytest

from pipeline.core.job_store import JobStatus, JobStore, SupervisionState
from pipeline.stages.key_info_extractor import KIEResult

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import export_cl_data as export_script


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "export.db")


@pytest.fixture
def store(db_path):
    return JobStore(
        db_path=db_path,
        artifacts_root=str(Path(db_path).parent / "artifacts"),
    )


def _create_completed_kie_job(
    store: JobStore,
    tmp_path: Path,
    suffix: str,
    confidence_score: float = 90.0,
    state: SupervisionState | None = None,
    correction_payload: dict | None = None,
    metadata: dict | None = None,
) -> str:
    input_file = tmp_path / f"{suffix}.pdf"
    input_file.write_bytes(b"pdf")
    output_dir = tmp_path / f"out_{suffix}"
    output_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = output_dir / "document.md"
    markdown_path.write_text(f"# {suffix}", encoding="utf-8")

    job_id = store.create_job(
        input_path=str(input_file),
        output_dir=str(output_dir),
        kie_config={"system_prompt": "extract", "key_info_llm_model": "test-model"},
        metadata=metadata,
    )
    store.update_status(job_id, JobStatus.PROCESSING)
    store.register_markdown_artifact(job_id, str(markdown_path))
    store.register_extraction_success(
        job_id=job_id,
        kie_result=KIEResult(
            key_info={"field": f"value_{suffix}"},
            system_prompt="sys",
            full_user_prompt=f"prompt {suffix}",
            raw_llm_response={"choices": [{"message": {"content": "ok"}}]},
            confidence_score=confidence_score,
            confidence_label="correct" if confidence_score >= 50 else "error",
        ),
        kie_config={
            "system_prompt": "extract",
            "llm_provider": "llamacpp",
            "key_info_llm_model": "test-model",
        },
    )
    store.update_status(job_id, JobStatus.COMPLETED)

    if state is not None:
        store.create_supervision_event(
            job_id=job_id,
            applied_state=state,
            actor_type="human",
            actor_id="reviewer",
            correction_payload=correction_payload,
            reason_code="test_review",
        )
    return job_id


def _run_script(monkeypatch, capsys, db_path: str, *args: str):
    monkeypatch.setattr(
        sys,
        "argv",
        ["export_cl_data.py", "--db-path", db_path, *args],
    )
    exit_code = export_script.main()
    captured = capsys.readouterr()
    return exit_code, captured.out, captured.err


def _latest_snapshot(store: JobStore) -> dict:
    with store._get_conn() as conn:
        row = conn.execute(
            """
            SELECT id
            FROM dataset_export_snapshots
            ORDER BY created_at DESC, id DESC
            LIMIT 1
            """
        ).fetchone()
    assert row is not None
    snapshot = store.get_raw_export_snapshot(row["id"])
    assert snapshot is not None
    return snapshot


def _read_bundle(bundle_path: Path) -> tuple[dict, list[dict]]:
    with zipfile.ZipFile(bundle_path, "r") as archive:
        manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
        rows = [
            json.loads(line)
            for line in archive.read("rows.jsonl").decode("utf-8").splitlines()
            if line.strip()
        ]
    return manifest, rows


def test_script_creates_snapshot_bundle_with_manifest_and_rows(
    store,
    db_path,
    tmp_path,
    monkeypatch,
    capsys,
):
    _create_completed_kie_job(store, tmp_path, "unreviewed")
    _create_completed_kie_job(
        store,
        tmp_path,
        "approved",
        state=SupervisionState.HUMAN_APPROVED,
    )
    _create_completed_kie_job(
        store,
        tmp_path,
        "corrected",
        state=SupervisionState.HUMAN_CORRECTED,
        correction_payload={"field": "fixed_value"},
    )

    exit_code, stdout, stderr = _run_script(
        monkeypatch,
        capsys,
        db_path,
        "--created-by",
        "mlops-bot",
        "--note",
        "nightly export",
    )

    assert exit_code == 0
    assert stderr == ""
    assert "Bundle:" in stdout

    snapshot = _latest_snapshot(store)
    assert snapshot["row_count"] == 3
    assert snapshot["created_by"] == "mlops-bot"
    assert snapshot["row_schema_version"] == "raw_dataset_row.v1"

    bundle_path = store.get_export_bundle_path(snapshot["snapshot_id"])
    assert bundle_path is not None
    assert bundle_path.exists()

    manifest, rows = _read_bundle(bundle_path)
    assert manifest["note"] == "nightly export"
    assert manifest["row_count"] == 3
    assert manifest["row_schema_version"] == "raw_dataset_row.v1"
    assert len(rows) == 3
    assert all(row["row_type"] == "raw_real_document" for row in rows)
    assert all(
        row["artifacts"]["source_file"]["storage_uri"].startswith("file:")
        for row in rows
    )


def test_script_only_reviewed_excludes_unreviewed_rows(
    store,
    db_path,
    tmp_path,
    monkeypatch,
    capsys,
):
    _create_completed_kie_job(store, tmp_path, "draft")
    _create_completed_kie_job(
        store,
        tmp_path,
        "approved",
        state=SupervisionState.HUMAN_APPROVED,
    )
    corrected_job_id = _create_completed_kie_job(
        store,
        tmp_path,
        "corrected",
        state=SupervisionState.HUMAN_CORRECTED,
        correction_payload={"field": "fixed_value"},
    )

    exit_code, _, _ = _run_script(monkeypatch, capsys, db_path, "--only-reviewed")

    assert exit_code == 0
    snapshot = _latest_snapshot(store)
    bundle_path = store.get_export_bundle_path(snapshot["snapshot_id"])
    assert bundle_path is not None

    _, rows = _read_bundle(bundle_path)
    assert len(rows) == 2
    assert {row["supervision"]["current_supervision_state"] for row in rows} == {
        SupervisionState.HUMAN_APPROVED.value,
        SupervisionState.HUMAN_CORRECTED.value,
    }

    corrected_row = next(
        row for row in rows if row["document"]["job_id"] == corrected_job_id
    )
    assert corrected_row["extraction"]["current_canonical_truth"] == {
        "field": "fixed_value"
    }


def test_script_document_id_filter_limits_export(
    store,
    db_path,
    tmp_path,
    monkeypatch,
    capsys,
):
    target_job_id = _create_completed_kie_job(
        store,
        tmp_path,
        "target",
        state=SupervisionState.HUMAN_APPROVED,
    )
    _create_completed_kie_job(
        store,
        tmp_path,
        "other",
        state=SupervisionState.HUMAN_APPROVED,
    )
    target_document_id = store.get_job(target_job_id).document_id

    exit_code, _, _ = _run_script(
        monkeypatch,
        capsys,
        db_path,
        "--document-id",
        target_document_id,
    )

    assert exit_code == 0
    snapshot = _latest_snapshot(store)
    assert snapshot["row_count"] == 1

    bundle_path = store.get_export_bundle_path(snapshot["snapshot_id"])
    assert bundle_path is not None
    _, rows = _read_bundle(bundle_path)
    assert [row["document"]["document_id"] for row in rows] == [target_document_id]


def test_script_augmentation_eligible_only_exports_only_seed_states(
    store,
    db_path,
    tmp_path,
    monkeypatch,
    capsys,
):
    _create_completed_kie_job(store, tmp_path, "unreviewed")
    _create_completed_kie_job(
        store,
        tmp_path,
        "rejected",
        state=SupervisionState.REJECTED,
    )
    _create_completed_kie_job(
        store,
        tmp_path,
        "approved",
        state=SupervisionState.HUMAN_APPROVED,
    )
    _create_completed_kie_job(
        store,
        tmp_path,
        "corrected_human",
        state=SupervisionState.HUMAN_CORRECTED,
        correction_payload={"field": "human_fixed"},
    )
    _create_completed_kie_job(
        store,
        tmp_path,
        "corrected_llm",
        state=SupervisionState.LLM_CORRECTED,
        correction_payload={"field": "llm_fixed"},
    )
    _create_completed_kie_job(
        store,
        tmp_path,
        "approved_xgb",
        state=SupervisionState.XGBOOST_APPROVED,
    )

    exit_code, _, _ = _run_script(
        monkeypatch,
        capsys,
        db_path,
        "--augmentation-eligible-only",
    )

    assert exit_code == 0
    snapshot = _latest_snapshot(store)
    bundle_path = store.get_export_bundle_path(snapshot["snapshot_id"])
    assert bundle_path is not None

    _, rows = _read_bundle(bundle_path)
    assert len(rows) == 4
    assert {
        row["supervision"]["current_supervision_state"] for row in rows
    } == {
        SupervisionState.HUMAN_APPROVED.value,
        SupervisionState.HUMAN_CORRECTED.value,
        SupervisionState.LLM_CORRECTED.value,
        SupervisionState.XGBOOST_APPROVED.value,
    }
    llm_row = next(
        row
        for row in rows
        if row["supervision"]["current_supervision_state"]
        == SupervisionState.LLM_CORRECTED.value
    )
    assert llm_row["extraction"]["current_canonical_truth"] == {"field": "llm_fixed"}


def test_script_prefers_original_file_name_from_job_metadata(
    store,
    db_path,
    tmp_path,
    monkeypatch,
    capsys,
):
    _create_completed_kie_job(
        store,
        tmp_path,
        "stored_upload_uuid",
        state=SupervisionState.HUMAN_APPROVED,
        metadata={"original_file_name": "2.pdf"},
    )

    exit_code, _, _ = _run_script(
        monkeypatch,
        capsys,
        db_path,
        "--augmentation-eligible-only",
    )

    assert exit_code == 0
    snapshot = _latest_snapshot(store)
    bundle_path = store.get_export_bundle_path(snapshot["snapshot_id"])
    assert bundle_path is not None

    _, rows = _read_bundle(bundle_path)
    assert rows[0]["document"]["source_file_name"] == "2.pdf"
