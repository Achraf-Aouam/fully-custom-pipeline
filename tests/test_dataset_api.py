"""
API tests for dataset status, raw export, and augmented dataset endpoints.
"""

from __future__ import annotations

import io
import json
import zipfile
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
        artifacts_root = str(Path(db_path).parent / "artifacts")
        self.job_store = JobStore(db_path=db_path, artifacts_root=artifacts_root)
        self.dispatcher = Dispatcher(self.job_store, InputQueue(maxsize=10))
        self.worker_pool = DummyWorkerPool()
        self.queue_maxsize = 10

    def start(self):
        return None

    def stop(self):
        return None


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("PIPELINE_DB_PATH", str(tmp_path / "dataset_api.db"))
    monkeypatch.setattr(api_main, "PipelineManager", DummyPipelineManager)
    with TestClient(api_main.app) as client:
        yield client


def _create_completed_lineage_job(
    store: JobStore,
    tmp_path: Path,
    suffix: str,
    state: SupervisionState | None = None,
    correction_payload: dict | None = None,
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

    if state is not None:
        store.create_supervision_event(
            job_id=job_id,
            applied_state=state,
            actor_type="human",
            actor_id="reviewer",
            correction_payload=correction_payload,
            reason_code="dataset_api_test",
        )
    return job_id


def _register_augmented_dataset(store: JobStore, tmp_path: Path) -> dict:
    bundle_path = tmp_path / "augmented_bundle.zip"
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("summary.json", json.dumps({"rows": 2}))

    dataset = store.register_augmented_dataset(
        dataset_role="AUGMENTED_TRAIN",
        source_system="data_augmentation",
        source_run_id="augment-run-001",
        target_schema_version="augmented_dataset_summary.v1",
        bundle_path=str(bundle_path),
        manifest={
            "dataset_kind": "augmented",
            "generator": "data_augmentation",
        },
        row_count=2,
        quarantined_count=1,
    )

    input_item = tmp_path / "item_input.json"
    input_item.write_text('{"prompt":"doc"}', encoding="utf-8")
    output_item = tmp_path / "item_output.json"
    output_item.write_text('{"answer":"field"}', encoding="utf-8")
    meta_item = tmp_path / "item_meta.json"
    meta_item.write_text('{"quality":"needs_review"}', encoding="utf-8")
    store.register_dataset_item(
        dataset_version_id=dataset["dataset_version_id"],
        input_artifact_path=str(input_item),
        output_artifact_path=str(output_item),
        meta_artifact_path=str(meta_item),
        is_quarantined=True,
        quality_flags={"reason": "low_confidence"},
    )
    return dataset


def test_admin_dataset_status_and_raw_export_endpoints(client, tmp_path):
    store = api_main.pipeline_manager.job_store
    _create_completed_lineage_job(store, tmp_path, "unreviewed")
    _create_completed_lineage_job(
        store,
        tmp_path,
        "approved",
        state=SupervisionState.HUMAN_APPROVED,
    )
    _create_completed_lineage_job(
        store,
        tmp_path,
        "corrected",
        state=SupervisionState.HUMAN_CORRECTED,
        correction_payload={"field": "fixed"},
    )

    status_resp = client.get("/admin/datasets/status")
    assert status_resp.status_code == 200
    status_payload = status_resp.json()
    assert status_payload["job_status_counts"]["COMPLETED"] == 3
    assert status_payload["supervision_state_counts"]["UNREVIEWED"] == 1
    assert status_payload["supervision_state_counts"]["HUMAN_APPROVED"] == 1
    assert status_payload["supervision_state_counts"]["HUMAN_CORRECTED"] == 1
    assert status_payload["dataset_readiness"]["completed_real_docs_with_extraction"] == 3
    assert status_payload["dataset_readiness"]["raw_export_eligible_docs"] == 3
    assert status_payload["dataset_readiness"]["augmentation_eligible_docs"] == 2

    create_resp = client.post(
        "/datasets/raw/exports",
        json={
            "filters": {"include_unreviewed": False},
            "created_by": "mlops-bot",
            "note": "nightly export",
        },
    )
    assert create_resp.status_code == 200
    snapshot = create_resp.json()
    assert snapshot["row_count"] == 2
    assert snapshot["created_by"] == "mlops-bot"

    get_resp = client.get(f"/datasets/raw/exports/{snapshot['snapshot_id']}")
    assert get_resp.status_code == 200
    assert get_resp.json()["snapshot_id"] == snapshot["snapshot_id"]

    download_resp = client.get(
        f"/datasets/raw/exports/{snapshot['snapshot_id']}/download"
    )
    assert download_resp.status_code == 200

    with zipfile.ZipFile(io.BytesIO(download_resp.content), "r") as archive:
        manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
        rows = [
            json.loads(line)
            for line in archive.read("rows.jsonl").decode("utf-8").splitlines()
            if line.strip()
        ]
    assert manifest["note"] == "nightly export"
    assert manifest["row_count"] == 2
    assert len(rows) == 2
    assert {
        row["supervision"]["current_supervision_state"] for row in rows
    } == {
        SupervisionState.HUMAN_APPROVED.value,
        SupervisionState.HUMAN_CORRECTED.value,
    }


def test_augmented_dataset_endpoints(client, tmp_path):
    store = api_main.pipeline_manager.job_store
    dataset = _register_augmented_dataset(store, tmp_path)

    list_resp = client.get("/datasets/augmented")
    assert list_resp.status_code == 200
    listed_ids = [row["dataset_version_id"] for row in list_resp.json()]
    assert dataset["dataset_version_id"] in listed_ids

    filtered_resp = client.get("/datasets/augmented?dataset_role=AUGMENTED_TRAIN")
    assert filtered_resp.status_code == 200
    assert filtered_resp.json()[0]["dataset_role"] == "AUGMENTED_TRAIN"

    detail_resp = client.get(f"/datasets/augmented/{dataset['dataset_version_id']}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["dataset_version_id"] == dataset["dataset_version_id"]
    assert detail["bundle_artifact"]["storage_uri"].startswith("file:")

    download_resp = client.get(
        f"/datasets/augmented/{dataset['dataset_version_id']}/download"
    )
    assert download_resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(download_resp.content), "r") as archive:
        assert "summary.json" in archive.namelist()

    with store._get_conn() as conn:
        item_count = conn.execute(
            "SELECT COUNT(*) FROM dataset_items WHERE dataset_version_id = ?",
            (dataset["dataset_version_id"],),
        ).fetchone()[0]
    assert item_count == 1


def test_raw_export_augmentation_eligible_only_filter(client, tmp_path):
    store = api_main.pipeline_manager.job_store
    _create_completed_lineage_job(store, tmp_path, "unreviewed")
    _create_completed_lineage_job(
        store,
        tmp_path,
        "rejected",
        state=SupervisionState.REJECTED,
    )
    _create_completed_lineage_job(
        store,
        tmp_path,
        "approved",
        state=SupervisionState.HUMAN_APPROVED,
    )
    _create_completed_lineage_job(
        store,
        tmp_path,
        "corrected_human",
        state=SupervisionState.HUMAN_CORRECTED,
        correction_payload={"field": "human_fixed"},
    )
    _create_completed_lineage_job(
        store,
        tmp_path,
        "corrected_llm",
        state=SupervisionState.LLM_CORRECTED,
        correction_payload={"field": "llm_fixed"},
    )
    _create_completed_lineage_job(
        store,
        tmp_path,
        "approved_xgb",
        state=SupervisionState.XGBOOST_APPROVED,
    )

    create_resp = client.post(
        "/datasets/raw/exports",
        json={
            "filters": {
                "augmentation_eligible_only": True,
            },
        },
    )
    assert create_resp.status_code == 200
    snapshot = create_resp.json()
    assert snapshot["row_count"] == 4

    download_resp = client.get(
        f"/datasets/raw/exports/{snapshot['snapshot_id']}/download"
    )
    assert download_resp.status_code == 200

    with zipfile.ZipFile(io.BytesIO(download_resp.content), "r") as archive:
        rows = [
            json.loads(line)
            for line in archive.read("rows.jsonl").decode("utf-8").splitlines()
            if line.strip()
        ]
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
