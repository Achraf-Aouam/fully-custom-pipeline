"""
Unit tests for pipeline.core.result_receiver module.
"""

import json
from pathlib import Path

import pytest
import sys

from configs.key_info_config import KeyInfoConfig
from pipeline.core.job_store import JobStore, JobStatus
from pipeline.core.queue import ResultQueue, JobResult
from pipeline.core.result_receiver import ResultReceiver
from pipeline.stages.key_info_extractor import KIEResult


class DummyExtractor:
    def __init__(self, config):
        self.config = config

    def process(self, markdown: str):
        return KIEResult(
            key_info={"field": "value"},
            system_prompt="test system prompt",
            full_user_prompt="test user prompt",
            raw_llm_response=None,
            confidence_score=90.0,
            confidence_label="correct",
        )


class FailingExtractor:
    def __init__(self, config):
        pass

    def process(self, markdown: str):
        raise RuntimeError("kie boom")


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "receiver_jobs.db")


@pytest.fixture
def store(db_path):
    return JobStore(db_path=db_path)


def test_start_and_stop_thread(store):
    receiver = ResultReceiver(
        result_queue=ResultQueue(),
        job_store=store,
        global_kie_config=KeyInfoConfig(),
    )
    receiver.start()
    receiver.stop()


def test_handle_failed_job_updates_status(store):
    job_id = store.create_job("/in/a.pdf", "/out/a")
    receiver = ResultReceiver(
        result_queue=ResultQueue(),
        job_store=store,
        global_kie_config=KeyInfoConfig(),
    )

    receiver._handle_result(
        JobResult(
            job_id=job_id,
            status="failed",
            output_dir="/out/a",
            markdown_path=None,
            kie_config=None,
            error="boom",
        )
    )

    job = store.get_job(job_id)
    assert job.status == JobStatus.FAILED
    assert job.error == "boom"


def test_run_kie_writes_key_info(tmp_path, store, monkeypatch):
    import pipeline.core.result_receiver as rr_mod

    monkeypatch.setattr(rr_mod, "KeyInfoExtractor", DummyExtractor)

    output_dir = tmp_path / "out"
    output_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = output_dir / "document.md"
    markdown_path.write_text("hello", encoding="utf-8")

    job_id = store.create_job(str(markdown_path), str(output_dir))
    receiver = ResultReceiver(
        result_queue=ResultQueue(),
        job_store=store,
        global_kie_config=KeyInfoConfig(),
    )

    receiver._run_kie(
        JobResult(
            job_id=job_id,
            status="success",
            output_dir=str(output_dir),
            markdown_path=str(markdown_path),
            kie_config={"system_prompt": "x"},
        )
    )

    key_info_path = output_dir / "key_info.json"
    assert key_info_path.exists()
    data = json.loads(key_info_path.read_text(encoding="utf-8"))
    assert data["field"] == "value"


def test_merge_kie_config_allows_overrides(tmp_path):
    base = KeyInfoConfig()
    receiver = ResultReceiver(
        result_queue=ResultQueue(),
        job_store=JobStore(str(tmp_path / "jobs.db")),
        global_kie_config=base,
    )

    merged = receiver._merge_kie_config(
        base,
        {
            "system_prompt": "custom",
            "extraction_keys": ["a", "b"],
            "regex_patterns": {"a": "1"},
            "regex_descriptions": {"a": "desc"},
            "validation_rules": {"a": "rule"},
            "force_prompt": {"prompt": "x"},
        },
    )

    assert merged.system_prompt == "custom"
    assert merged.extraction_keys == ["a", "b"]
    assert merged.regex_patterns == {"a": "1"}
    assert merged.regex_descriptions == {"a": "desc"}
    assert merged.validation_rules == {"a": "rule"}
    assert merged.force_prompt == {"prompt": "x"}


def test_merge_kie_config_blocks_disallowed_keys(tmp_path):
    base = KeyInfoConfig()
    receiver = ResultReceiver(
        result_queue=ResultQueue(),
        job_store=JobStore(str(tmp_path / "jobs.db")),
        global_kie_config=base,
    )

    merged = receiver._merge_kie_config(base, {"llm_provider": "openai"})
    assert merged.llm_provider == base.llm_provider


def test_handle_success_job_runs_kie(tmp_path, store, monkeypatch):
    import pipeline.core.result_receiver as rr_mod

    monkeypatch.setattr(rr_mod, "KeyInfoExtractor", DummyExtractor)

    output_dir = tmp_path / "out"
    output_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = output_dir / "document.md"
    markdown_path.write_text("hello", encoding="utf-8")

    job_id = store.create_job(str(markdown_path), str(output_dir))
    store.update_status(job_id, JobStatus.PROCESSING)

    receiver = ResultReceiver(
        result_queue=ResultQueue(),
        job_store=store,
        global_kie_config=KeyInfoConfig(),
    )

    receiver._handle_result(
        JobResult(
            job_id=job_id,
            status="success",
            output_dir=str(output_dir),
            markdown_path=str(markdown_path),
            kie_config={"system_prompt": "x"},
        )
    )

    job = store.get_job(job_id)
    assert job.status == JobStatus.COMPLETED
    assert (output_dir / "key_info.json").exists()


def test_handle_kie_failure_marks_partial(tmp_path, store, monkeypatch):
    import pipeline.core.result_receiver as rr_mod

    monkeypatch.setattr(rr_mod, "KeyInfoExtractor", FailingExtractor)

    output_dir = tmp_path / "out"
    output_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = output_dir / "document.md"
    markdown_path.write_text("hello", encoding="utf-8")

    job_id = store.create_job(str(markdown_path), str(output_dir))
    store.update_status(job_id, JobStatus.PROCESSING)

    receiver = ResultReceiver(
        result_queue=ResultQueue(),
        job_store=store,
        global_kie_config=KeyInfoConfig(),
    )

    receiver._handle_result(
        JobResult(
            job_id=job_id,
            status="success",
            output_dir=str(output_dir),
            markdown_path=str(markdown_path),
            kie_config={"system_prompt": "x"},
        )
    )

    job = store.get_job(job_id)
    assert job.status == JobStatus.COMPLETED_PARTIAL
    assert "KIE failed" in (job.error or "")


def test_notify_callback_invoked(store):
    events = []

    def on_change(job_id, status):
        events.append((job_id, status))

    job_id = store.create_job("/in/a.pdf", "/out/a")
    receiver = ResultReceiver(
        result_queue=ResultQueue(),
        job_store=store,
        global_kie_config=KeyInfoConfig(),
        on_status_change=on_change,
    )

    receiver._handle_result(
        JobResult(
            job_id=job_id,
            status="failed",
            output_dir="/out/a",
            markdown_path=None,
            kie_config=None,
            error="boom",
        )
    )

    assert events
    assert events[-1][0] == job_id
    assert events[-1][1] == JobStatus.FAILED


def test_fire_webhook_success_and_failure(store, monkeypatch):
    calls = []

    def fake_post(url, json=None, timeout=None):
        calls.append((url, json, timeout))
        return None

    fake_httpx = type("H", (), {"post": fake_post})
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)

    job_id = store.create_job("/in/a.pdf", "/out/a", webhook_url="http://example")
    store.update_status(job_id, JobStatus.COMPLETED)

    receiver = ResultReceiver(
        result_queue=ResultQueue(),
        job_store=store,
        global_kie_config=KeyInfoConfig(),
    )

    receiver._fire_webhook(job_id)
    assert calls


def test_fire_webhook_failure_does_not_raise(store, monkeypatch):
    def fake_post(*args, **kwargs):
        raise RuntimeError("network down")

    fake_httpx = type("H", (), {"post": fake_post})
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)

    job_id = store.create_job("/in/a.pdf", "/out/a", webhook_url="http://example")
    store.update_status(job_id, JobStatus.COMPLETED)

    receiver = ResultReceiver(
        result_queue=ResultQueue(),
        job_store=store,
        global_kie_config=KeyInfoConfig(),
    )

    receiver._fire_webhook(job_id)
