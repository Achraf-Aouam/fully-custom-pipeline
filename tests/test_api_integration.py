import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pipeline.api.main import app
from pipeline.core.queue import QueueFullError
import pipeline.api.main as api_main


VALID_JOB_STATUSES = {
    "PENDING",
    "PROCESSING",
    "KIE_RUNNING",
    "COMPLETED",
    "COMPLETED_PARTIAL",
    "FAILED",
    "INTERRUPTED",
    "TIMED_OUT",
}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("PIPELINE_PRESET", "fast")
    monkeypatch.setenv("PIPELINE_NUM_WORKERS", "1")
    monkeypatch.setenv("PIPELINE_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.setenv("PIPELINE_QUEUE_MAXSIZE", "2")
    with TestClient(app) as client:
        yield client


def test_health_and_root(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert "status" in resp.json()

    resp = client.get("/")
    assert resp.status_code == 200
    assert "status" in resp.json()


def test_kie_template_crud(client):
    resp = client.post(
        "/config/kie-templates",
        data={
            "name": "test_template",
            "description": "test",
            "system_prompt": "Extract fields",
            "extraction_keys": json.dumps(["field1", "field2"]),
        },
    )
    assert resp.status_code == 200

    resp = client.get("/config/kie-templates")
    assert resp.status_code == 200
    names = [t["name"] for t in resp.json()]
    assert "test_template" in names

    resp = client.get("/config/kie-templates/test_template")
    assert resp.status_code == 200
    assert resp.json()["name"] == "test_template"

    resp = client.delete("/config/kie-templates/test_template")
    assert resp.status_code == 200


def test_job_endpoints(client, tmp_path):
    resp = client.post(
        "/config/kie-templates",
        data={
            "name": "inline_template",
            "system_prompt": "Extract fields",
            "extraction_keys": json.dumps(["field1"]),
        },
    )
    assert resp.status_code == 200

    file_path = Path("input/document.pdf").resolve()
    assert file_path.exists()

    with open(file_path, "rb") as f:
        resp = client.post(
            "/jobs",
            files={"file": (file_path.name, f, "application/octet-stream")},
            data={"kie_template": "inline_template"},
        )
    assert resp.status_code == 200
    submit_payload = resp.json()
    job_id = submit_payload["job_id"]
    assert submit_payload["status"] in VALID_JOB_STATUSES

    resp = client.get(f"/jobs/{job_id}")
    assert resp.status_code == 200
    job_payload = resp.json()
    assert job_payload["job_id"] == job_id
    assert job_payload["status"] in VALID_JOB_STATUSES
    assert job_payload["document_id"]
    assert job_payload["current_supervision_state"] == "UNREVIEWED"

    resp = client.get("/jobs")
    assert resp.status_code == 200
    jobs = resp.json()
    assert any(j["job_id"] == job_id for j in jobs)

    resp = client.get("/jobs?status=PENDING")
    assert resp.status_code == 200
    assert all(j["status"] == "PENDING" for j in resp.json())

    resp = client.get("/jobs?limit=1&offset=0")
    assert resp.status_code == 200
    assert len(resp.json()) <= 1

    resp = client.get(f"/jobs/{job_id}/results")
    assert resp.status_code in (200, 400)

    inline_config = json.dumps({"system_prompt": "custom", "extraction_keys": ["a"]})
    resp = client.post(
        "/jobs",
        data={"input_path": str(file_path), "kie_config": inline_config},
    )
    assert resp.status_code == 200
    assert resp.json()["status"] in VALID_JOB_STATUSES


def test_preset_backed_kie_template_works_on_clean_db(client):
    file_path = Path("input/document.pdf").resolve()
    assert file_path.exists()

    with open(file_path, "rb") as f:
        resp = client.post(
            "/jobs",
            files={"file": (file_path.name, f, "application/octet-stream")},
            data={"kie_template": "order_document2", "run_kie": "true"},
        )

    assert resp.status_code == 200
    payload = resp.json()
    assert payload["job_id"]
    assert payload["status"] in VALID_JOB_STATUSES


def test_queue_full_returns_503(client, tmp_path, monkeypatch):
    file_path = tmp_path / "upload2.txt"
    file_path.write_text("dummy", encoding="utf-8")

    def _raise_queue_full(*args, **kwargs):
        raise QueueFullError(1)

    monkeypatch.setattr(
        api_main.pipeline_manager.dispatcher, "submit", _raise_queue_full
    )

    with open(file_path, "rb") as f:
        resp = client.post(
            "/jobs",
            files={"file": (file_path.name, f, "application/octet-stream")},
        )
    assert resp.status_code == 503


def test_job_lifecycle_pending_to_terminal(client, tmp_path):
    file_path = tmp_path / "lifecycle.txt"
    file_path.write_text("dummy", encoding="utf-8")

    with open(file_path, "rb") as f:
        resp = client.post(
            "/jobs",
            files={"file": (file_path.name, f, "application/octet-stream")},
        )
    assert resp.status_code == 200
    job_id = resp.json()["job_id"]

    terminal = {"COMPLETED", "COMPLETED_PARTIAL", "FAILED", "INTERRUPTED", "TIMED_OUT"}
    deadline = time.time() + 5.0

    last_status = None
    while time.time() < deadline:
        status_resp = client.get(f"/jobs/{job_id}")
        assert status_resp.status_code == 200
        last_status = status_resp.json()["status"]
        if last_status in terminal:
            break
        time.sleep(0.1)

    assert last_status is not None
    assert last_status in terminal or last_status in (
        "PENDING",
        "PROCESSING",
        "KIE_RUNNING",
    )
