"""
API tests for the compatibility review endpoint and the canonical
supervision-event endpoint.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import pipeline.api.main as api_main
from pipeline.core.dispatcher import Dispatcher
from pipeline.core.job_store import JobStatus, JobStore, SupervisionState
from pipeline.core.queue import InputQueue
from pipeline.stages.key_info_extractor import KIEResult


class DummyWorkerPool:
    def health_check(self):
        return {"total": 0, "alive": 0, "dead_workers": []}


class DummyPipelineManager:
    def __init__(self, *args, **kwargs):
        db_path = kwargs.get("db_path")
        self.job_store = JobStore(db_path=db_path)
        self.dispatcher = Dispatcher(self.job_store, InputQueue(maxsize=10))
        self.worker_pool = DummyWorkerPool()
        self.queue_maxsize = 10

    def start(self):
        return None

    def stop(self):
        return None


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("PIPELINE_DB_PATH", str(tmp_path / "review.db"))
    monkeypatch.setattr(api_main, "PipelineManager", DummyPipelineManager)
    with TestClient(api_main.app) as client:
        yield client


def _create_completed_lineage_job(store: JobStore, tmp_path: Path, suffix: str = "") -> str:
    input_file = tmp_path / f"doc{suffix}.pdf"
    input_file.write_bytes(b"pdf")
    output_dir = tmp_path / f"out{suffix}"
    output_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = output_dir / "document.md"
    markdown_path.write_text("hello", encoding="utf-8")

    job_id = store.create_job(
        input_path=str(input_file),
        output_dir=str(output_dir),
        kie_config={"system_prompt": "extract"},
    )
    store.update_status(job_id, JobStatus.PROCESSING)
    store.register_markdown_artifact(job_id, str(markdown_path))
    store.register_extraction_success(
        job_id=job_id,
        kie_result=KIEResult(
            key_info={"vin": f"VIN{suffix}", "confidence": "80.00% - correct"},
            system_prompt="sys",
            full_user_prompt="prompt",
            raw_llm_response={"choices": []},
            confidence_score=80.0,
            confidence_label="correct",
        ),
        kie_config={"system_prompt": "extract", "llm_provider": "llamacpp", "key_info_llm_model": "test-model"},
    )
    store.update_status(job_id, JobStatus.COMPLETED)
    return job_id


def test_patch_review_approve_as_is(client, tmp_path):
    store = api_main.pipeline_manager.job_store
    job_id = _create_completed_lineage_job(store, tmp_path, suffix="approve")

    resp = client.patch(
        f"/jobs/{job_id}/review",
        json={"corrected_key_info": None, "reviewer": "achraf"},
    )

    assert resp.status_code == 200
    payload = resp.json()
    assert payload["job_id"] == job_id
    assert payload["was_corrected"] is False
    assert payload["current_supervision_state"] == SupervisionState.HUMAN_APPROVED.value
    assert payload["augmentation_eligible"] is True

    job = store.get_job(job_id)
    assert job.current_supervision_state == SupervisionState.HUMAN_APPROVED


def test_patch_review_with_correction_updates_current_truth(client, tmp_path):
    store = api_main.pipeline_manager.job_store
    job_id = _create_completed_lineage_job(store, tmp_path, suffix="correct")

    resp = client.patch(
        f"/jobs/{job_id}/review",
        json={"corrected_key_info": {"vin": "FIXED123"}, "reviewer": "achraf"},
    )

    assert resp.status_code == 200
    payload = resp.json()
    assert payload["was_corrected"] is True
    assert payload["current_supervision_state"] == SupervisionState.HUMAN_CORRECTED.value

    truth = store.get_current_canonical_truth(job_id)
    assert truth["vin"] == "FIXED123"

    key_info_path = Path(store.get_job(job_id).output_dir) / "key_info.json"
    assert json.loads(key_info_path.read_text(encoding="utf-8"))["vin"] == "FIXED123"


def test_post_supervision_event_reject(client, tmp_path):
    store = api_main.pipeline_manager.job_store
    job_id = _create_completed_lineage_job(store, tmp_path, suffix="reject")

    resp = client.post(
        f"/jobs/{job_id}/supervision-events",
        json={
            "applied_state": SupervisionState.REJECTED.value,
            "actor": {"type": "human", "id": "achraf"},
            "reason_code": "bad_doc",
        },
    )

    assert resp.status_code == 200
    payload = resp.json()
    assert payload["job_id"] == job_id
    assert payload["current_supervision_state"] == SupervisionState.REJECTED.value
    assert payload["augmentation_eligible"] is False


def test_pending_review_endpoint_orders_lowest_confidence_first(client, tmp_path):
    store = api_main.pipeline_manager.job_store
    low = _create_completed_lineage_job(store, tmp_path, suffix="low")
    high = _create_completed_lineage_job(store, tmp_path, suffix="high")

    conn = api_main.pipeline_manager.job_store._get_conn()
    with conn:
        conn.execute(
            "UPDATE extraction_runs SET confidence_score = 10.0 WHERE id = (SELECT latest_extraction_run_id FROM jobs WHERE id = ?)",
            (low,),
        )
        conn.execute(
            "UPDATE extraction_runs SET confidence_score = 95.0 WHERE id = (SELECT latest_extraction_run_id FROM jobs WHERE id = ?)",
            (high,),
        )

    resp = client.get("/jobs/pending-review")
    assert resp.status_code == 200
    payload = resp.json()
    ids = [item["job_id"] for item in payload]
    assert ids.index(low) < ids.index(high)
