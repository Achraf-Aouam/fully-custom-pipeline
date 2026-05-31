"""
Lineage-focused tests for the schema reset.

This file replaces the old training_artifacts-table assertions with checks for:
  - lineage table bootstrap
  - extraction run and artifact registration
  - append-only correction flow
  - pending-review and current-truth behavior
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from pipeline.core.job_store import JobStore, JobStatus, SupervisionState
from pipeline.stages.key_info_extractor import KIEResult


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "lineage.db")


@pytest.fixture
def store(db_path):
    return JobStore(db_path=db_path, artifacts_root=str(Path(db_path).parent / "artifacts"))


def _create_completed_kie_job(store: JobStore, tmp_path: Path, suffix: str = "") -> str:
    input_file = tmp_path / f"doc{suffix}.pdf"
    input_file.write_bytes(b"pdf")
    output_dir = tmp_path / f"out{suffix}"
    output_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = output_dir / "document.md"
    markdown_path.write_text(f"# doc {suffix}", encoding="utf-8")

    job_id = store.create_job(
        input_path=str(input_file),
        output_dir=str(output_dir),
        kie_config={"system_prompt": "extract", "key_info_llm_model": "test-model"},
    )
    store.update_status(job_id, JobStatus.PROCESSING)
    store.register_markdown_artifact(job_id, str(markdown_path))
    store.register_extraction_success(
        job_id=job_id,
        kie_result=KIEResult(
            key_info={"vin": f"VIN{suffix}", "confidence": "91.00% - correct"},
            system_prompt="sys",
            full_user_prompt="prompt",
            raw_llm_response={"choices": [{"logprobs": {"tokens": [1, 2]}}]},
            confidence_score=91.0,
            confidence_label="correct",
        ),
        kie_config={"system_prompt": "extract", "llm_provider": "llamacpp", "key_info_llm_model": "test-model"},
    )
    store.update_status(job_id, JobStatus.COMPLETED)
    return job_id


def test_bootstrap_creates_lineage_tables(store):
    conn = sqlite3.connect(store.db_path)
    tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    conn.close()
    expected = {
        "schema_meta",
        "documents",
        "artifacts",
        "jobs",
        "extraction_runs",
        "extraction_outputs",
        "supervision_events",
        "dataset_export_snapshots",
        "dataset_versions",
        "dataset_items",
        "pipeline_runs",
        "step_runs",
        "model_invocations",
        "kie_templates",
    }
    assert expected.issubset(tables)


def test_jobs_table_drops_legacy_review_columns(store):
    conn = sqlite3.connect(store.db_path)
    cols = {row[1] for row in conn.execute("PRAGMA table_info(jobs)").fetchall()}
    conn.close()
    assert "document_id" in cols
    assert "latest_extraction_run_id" in cols
    assert "is_reviewed" not in cols
    assert "reviewed_at" not in cols
    assert "reviewed_by" not in cols
    assert "confidence" not in cols


def test_register_extraction_success_creates_run_outputs_and_artifacts(store, tmp_path):
    job_id = _create_completed_kie_job(store, tmp_path, suffix="a")
    job = store.get_job(job_id)

    assert job is not None
    assert job.latest_extraction_run_id is not None
    assert job.confidence == pytest.approx(91.0)
    assert job.current_supervision_state == SupervisionState.UNREVIEWED

    conn = sqlite3.connect(store.db_path)
    conn.row_factory = sqlite3.Row
    run = conn.execute(
        "SELECT * FROM extraction_runs WHERE id = ?",
        (job.latest_extraction_run_id,),
    ).fetchone()
    outputs = conn.execute(
        "SELECT output_role, is_current FROM extraction_outputs WHERE extraction_run_id = ? ORDER BY created_at",
        (job.latest_extraction_run_id,),
    ).fetchall()
    raw_artifact = conn.execute(
        "SELECT storage_uri FROM artifacts WHERE producer_run_id = ? AND artifact_role = 'RAW_LLM_RESPONSE'",
        (job.latest_extraction_run_id,),
    ).fetchone()
    conn.close()

    assert run["status"] == "SUCCEEDED"
    assert [row["output_role"] for row in outputs] == [
        "ORIGINAL_LLM_OUTPUT",
        "CURRENT_CANONICAL_TRUTH",
    ]
    assert [row["is_current"] for row in outputs] == [0, 1]
    assert raw_artifact is not None


def test_correction_flow_is_append_only_and_updates_current_truth(store, tmp_path):
    job_id = _create_completed_kie_job(store, tmp_path, suffix="b")
    original_truth = store.get_current_canonical_truth(job_id)

    event = store.create_supervision_event(
        job_id=job_id,
        applied_state=SupervisionState.HUMAN_CORRECTED,
        actor_type="human",
        actor_id="reviewer",
        correction_payload={"vin": "FIXEDVIN"},
        reason_code="manual_fix",
    )
    updated_truth = store.get_current_canonical_truth(job_id)

    conn = sqlite3.connect(store.db_path)
    conn.row_factory = sqlite3.Row
    outputs = conn.execute(
        """
        SELECT output_role, is_current
        FROM extraction_outputs
        WHERE document_id = (SELECT document_id FROM jobs WHERE id = ?)
        ORDER BY created_at
        """,
        (job_id,),
    ).fetchall()
    events = conn.execute(
        "SELECT applied_state FROM supervision_events WHERE document_id = (SELECT document_id FROM jobs WHERE id = ?)",
        (job_id,),
    ).fetchall()
    conn.close()

    assert original_truth["vin"] != updated_truth["vin"]
    assert updated_truth["vin"] == "FIXEDVIN"
    assert event["current_supervision_state"] == SupervisionState.HUMAN_CORRECTED.value
    assert [row["applied_state"] for row in events] == ["HUMAN_CORRECTED"]
    assert [row["output_role"] for row in outputs] == [
        "ORIGINAL_LLM_OUTPUT",
        "CURRENT_CANONICAL_TRUTH",
        "HUMAN_CORRECTION",
        "CURRENT_CANONICAL_TRUTH",
    ]
    assert [row["is_current"] for row in outputs] == [0, 0, 0, 1]


def test_pending_review_orders_by_confidence_and_excludes_reviewed(store, tmp_path):
    low = _create_completed_kie_job(store, tmp_path, suffix="low")
    high = _create_completed_kie_job(store, tmp_path, suffix="high")

    # Lower the second job's confidence manually to create sort separation.
    conn = sqlite3.connect(store.db_path)
    conn.execute(
        "UPDATE extraction_runs SET confidence_score = 12.0 WHERE id = (SELECT latest_extraction_run_id FROM jobs WHERE id = ?)",
        (low,),
    )
    conn.execute(
        "UPDATE extraction_runs SET confidence_score = 88.0 WHERE id = (SELECT latest_extraction_run_id FROM jobs WHERE id = ?)",
        (high,),
    )
    conn.commit()
    conn.close()

    store.create_supervision_event(
        job_id=high,
        applied_state=SupervisionState.HUMAN_APPROVED,
        actor_type="human",
        actor_id="reviewer",
    )

    pending = store.list_pending_review()
    pending_ids = [job.id for job in pending]
    assert low in pending_ids
    assert high not in pending_ids


def test_failed_extraction_run_does_not_create_current_truth(store, tmp_path):
    input_file = tmp_path / "failed.pdf"
    input_file.write_bytes(b"pdf")
    output_dir = tmp_path / "failed-out"
    output_dir.mkdir(parents=True, exist_ok=True)
    job_id = store.create_job(
        input_path=str(input_file),
        output_dir=str(output_dir),
        kie_config={"system_prompt": "extract"},
    )

    run_id = store.register_extraction_failure(
        job_id=job_id,
        kie_config={"system_prompt": "extract"},
        error="boom",
    )

    assert run_id is not None
    assert store.get_current_canonical_truth(job_id) is None
