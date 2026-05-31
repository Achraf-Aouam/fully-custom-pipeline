"""
Integration-style tests for pipeline.core.pipeline_manager.
"""

import time
from pathlib import Path

import pytest

from configs.pipeline_config import PipelineConfig
from configs.key_info_config import KeyInfoConfig
from pipeline.core.job_store import JobStatus
from pipeline.core.queue import JobResult, QueueFullError
from pipeline.stages.key_info_extractor import KIEResult


class DummyWorkerPool:
    def __init__(self, *args, **kwargs):
        self.started = False
        self.stopped = False
        self.restart_calls = 0

    def start(self, timeout: float = 120.0):
        self.started = True

    def stop(self, timeout: float = 30.0):
        self.stopped = True

    def health_check(self):
        return {"total": 0, "alive": 0, "dead_workers": []}

    def restart_dead(self, timeout: float = 120.0):
        self.restart_calls += 1
        return {"requested": 0, "restarted": []}


class DummyResultReceiver:
    def __init__(self, *args, **kwargs):
        self.started = 0
        self.stopped = 0
        self._alive = False

    def start(self):
        self.started += 1
        self._alive = True

    def stop(self):
        self.stopped += 1
        self._alive = False

    @property
    def is_alive(self):
        return self._alive


class DummyExtractor:
    def __init__(self, config):
        self.config = config
        EXTRACTOR_CONFIGS.append(config)

    def process(self, markdown: str):
        return KIEResult(
            key_info={"field": "value"},
            system_prompt=self.config.system_prompt,
            full_user_prompt="prompt",
            raw_llm_response={"choices": []},
            confidence_score=90.0,
            confidence_label="correct",
        )


EXTRACTOR_CONFIGS = []


def _fake_config():
    return {
        "pipeline": PipelineConfig(use_key_info_extraction=True),
        "key_info": KeyInfoConfig(),
    }


def test_pipeline_manager_start_stop_calls(monkeypatch, tmp_path):
    import pipeline.core.pipeline_manager as pm

    monkeypatch.setattr(pm, "load_config", lambda preset=None: _fake_config())
    monkeypatch.setattr(pm, "WorkerPool", DummyWorkerPool)
    monkeypatch.setattr(pm, "ResultReceiver", DummyResultReceiver)

    manager = pm.PipelineManager(
        pipeline_preset="balanced",
        num_workers=1,
        db_path=str(tmp_path / "jobs.db"),
        queue_maxsize=2,
    )
    manager.start()
    manager.stop()

    assert manager.worker_pool.started is True
    assert manager.worker_pool.stopped is True


def test_pipeline_manager_job_lifecycle(tmp_path, monkeypatch):
    import pipeline.core.pipeline_manager as pm
    import pipeline.core.result_receiver as rr_mod

    monkeypatch.setattr(pm, "load_config", lambda preset=None: _fake_config())
    monkeypatch.setattr(pm, "WorkerPool", DummyWorkerPool)
    monkeypatch.setattr(rr_mod, "KeyInfoExtractor", DummyExtractor)

    manager = pm.PipelineManager(
        pipeline_preset="balanced",
        num_workers=1,
        db_path=str(tmp_path / "jobs.db"),
        queue_maxsize=2,
    )
    manager.start()

    input_file = tmp_path / "doc.txt"
    input_file.write_text("hello", encoding="utf-8")
    output_dir = tmp_path / "out"

    job_id = manager.dispatcher.submit(
        str(input_file),
        str(output_dir),
        kie_config={"system_prompt": "custom"},
    )
    payload = manager.input_queue.get(timeout=1.0)

    manager.job_store.update_status(job_id, JobStatus.PROCESSING)

    markdown_path = Path(payload.output_dir) / "document.md"
    markdown_path.write_text("hello", encoding="utf-8")

    manager.result_queue.put(
        JobResult(
            job_id=job_id,
            status="success",
            output_dir=payload.output_dir,
            markdown_path=str(markdown_path),
            kie_config=payload.kie_config,
        )
    )

    deadline = time.time() + 5.0
    while time.time() < deadline:
        job = manager.job_store.get_job(job_id)
        if job and job.status == JobStatus.COMPLETED:
            break
        time.sleep(0.05)

    job = manager.job_store.get_job(job_id)
    assert job.status == JobStatus.COMPLETED
    assert (Path(payload.output_dir) / "key_info.json").exists()

    manager.stop()


def test_health_monitor_marks_stale_jobs(tmp_path, monkeypatch):
    import pipeline.core.pipeline_manager as pm

    monkeypatch.setattr(pm, "load_config", lambda preset=None: _fake_config())
    monkeypatch.setattr(pm, "WorkerPool", DummyWorkerPool)
    monkeypatch.setattr(pm, "ResultReceiver", DummyResultReceiver)

    manager = pm.PipelineManager(
        pipeline_preset="balanced",
        num_workers=1,
        db_path=str(tmp_path / "jobs.db"),
        queue_maxsize=2,
    )

    job_id = manager.job_store.create_job("/in/a.pdf", "/out/a")
    manager.job_store.update_status(job_id, JobStatus.PROCESSING)

    monkeypatch.setattr(
        manager.job_store,
        "detect_stale_jobs",
        lambda max_age_seconds=3600: [job_id],
    )

    manager.start()
    time.sleep(0.2)
    manager.stop()

    job = manager.job_store.get_job(job_id)
    assert job.status == JobStatus.TIMED_OUT


def test_health_monitor_restarts_dead_workers(tmp_path, monkeypatch):
    import pipeline.core.pipeline_manager as pm

    class DeadWorkerPool(DummyWorkerPool):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.dead_workers = [0]

        def health_check(self):
            return {"total": 1, "alive": 0, "dead_workers": self.dead_workers}

        def restart_dead(self, timeout: float = 120.0):
            self.restart_calls += 1
            self.dead_workers = []
            return {"requested": 1, "restarted": [0]}

    monkeypatch.setattr(pm, "load_config", lambda preset=None: _fake_config())
    monkeypatch.setattr(pm, "WorkerPool", DeadWorkerPool)
    monkeypatch.setattr(pm, "ResultReceiver", DummyResultReceiver)

    manager = pm.PipelineManager(
        pipeline_preset="balanced",
        num_workers=1,
        db_path=str(tmp_path / "jobs.db"),
        queue_maxsize=2,
    )

    manager.start()
    time.sleep(0.2)
    manager.stop()

    assert manager.worker_pool.restart_calls >= 1


def test_health_monitor_restarts_result_receiver(tmp_path, monkeypatch):
    import pipeline.core.pipeline_manager as pm

    monkeypatch.setattr(pm, "load_config", lambda preset=None: _fake_config())
    monkeypatch.setattr(pm, "WorkerPool", DummyWorkerPool)

    class FlakyResultReceiver(DummyResultReceiver):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._first = True

        def start(self):
            self.started += 1
            if self._first:
                self._first = False
                self._alive = False
            else:
                self._alive = True

    monkeypatch.setattr(pm, "ResultReceiver", FlakyResultReceiver)

    manager = pm.PipelineManager(
        pipeline_preset="balanced",
        num_workers=1,
        db_path=str(tmp_path / "jobs.db"),
        queue_maxsize=2,
    )

    manager.start()
    time.sleep(0.2)
    manager.stop()

    assert manager.result_receiver.started >= 2


def test_pipeline_manager_per_job_kie_config_end_to_end(tmp_path, monkeypatch):
    import pipeline.core.pipeline_manager as pm
    import pipeline.core.result_receiver as rr_mod

    EXTRACTOR_CONFIGS.clear()

    monkeypatch.setattr(pm, "load_config", lambda preset=None: _fake_config())
    monkeypatch.setattr(pm, "WorkerPool", DummyWorkerPool)
    monkeypatch.setattr(rr_mod, "KeyInfoExtractor", DummyExtractor)

    manager = pm.PipelineManager(
        pipeline_preset="balanced",
        num_workers=1,
        db_path=str(tmp_path / "jobs.db"),
        queue_maxsize=2,
    )
    manager.start()

    input_file = tmp_path / "doc.txt"
    input_file.write_text("hello", encoding="utf-8")
    output_dir = tmp_path / "out"

    job_id = manager.dispatcher.submit(
        str(input_file),
        str(output_dir),
        kie_config={"system_prompt": "custom", "extraction_keys": ["field_a"]},
    )
    payload = manager.input_queue.get(timeout=1.0)
    manager.job_store.update_status(job_id, JobStatus.PROCESSING)

    markdown_path = Path(payload.output_dir) / "document.md"
    markdown_path.write_text("hello", encoding="utf-8")

    manager.result_queue.put(
        JobResult(
            job_id=job_id,
            status="success",
            output_dir=payload.output_dir,
            markdown_path=str(markdown_path),
            kie_config=payload.kie_config,
        )
    )

    deadline = time.time() + 5.0
    while time.time() < deadline:
        job = manager.job_store.get_job(job_id)
        if job and job.status == JobStatus.COMPLETED:
            break
        time.sleep(0.05)

    assert EXTRACTOR_CONFIGS
    assert EXTRACTOR_CONFIGS[-1].system_prompt == "custom"
    assert "field_a" in EXTRACTOR_CONFIGS[-1].extraction_keys

    manager.stop()


def test_pipeline_manager_multiple_jobs(tmp_path, monkeypatch):
    import pipeline.core.pipeline_manager as pm
    import pipeline.core.result_receiver as rr_mod

    monkeypatch.setattr(pm, "load_config", lambda preset=None: _fake_config())
    monkeypatch.setattr(pm, "WorkerPool", DummyWorkerPool)
    monkeypatch.setattr(rr_mod, "KeyInfoExtractor", DummyExtractor)

    manager = pm.PipelineManager(
        pipeline_preset="balanced",
        num_workers=1,
        db_path=str(tmp_path / "jobs.db"),
        queue_maxsize=5,
    )
    manager.start()

    jobs = []
    for i in range(3):
        input_file = tmp_path / f"doc_{i}.txt"
        input_file.write_text("hello", encoding="utf-8")
        output_dir = tmp_path / f"out_{i}"
        job_id = manager.dispatcher.submit(
            str(input_file),
            str(output_dir),
            kie_config={"system_prompt": f"custom_{i}"},
        )
        payload = manager.input_queue.get(timeout=1.0)
        manager.job_store.update_status(job_id, JobStatus.PROCESSING)

        markdown_path = Path(payload.output_dir) / "document.md"
        markdown_path.write_text("hello", encoding="utf-8")

        manager.result_queue.put(
            JobResult(
                job_id=job_id,
                status="success",
                output_dir=payload.output_dir,
                markdown_path=str(markdown_path),
                kie_config=payload.kie_config,
            )
        )
        jobs.append((job_id, Path(payload.output_dir)))

    deadline = time.time() + 5.0
    completed = set()
    while time.time() < deadline and len(completed) < len(jobs):
        for job_id, _ in jobs:
            job = manager.job_store.get_job(job_id)
            if job and job.status == JobStatus.COMPLETED:
                completed.add(job_id)
        time.sleep(0.05)

    assert len(completed) == len(jobs)
    for _, out_dir in jobs:
        assert (out_dir / "key_info.json").exists()

    manager.stop()


def test_queue_backpressure(tmp_path, monkeypatch):
    import pipeline.core.pipeline_manager as pm

    monkeypatch.setattr(pm, "load_config", lambda preset=None: _fake_config())
    monkeypatch.setattr(pm, "WorkerPool", DummyWorkerPool)
    monkeypatch.setattr(pm, "ResultReceiver", DummyResultReceiver)

    manager = pm.PipelineManager(
        pipeline_preset="balanced",
        num_workers=1,
        db_path=str(tmp_path / "jobs.db"),
        queue_maxsize=1,
    )

    input_file = tmp_path / "doc.txt"
    input_file.write_text("hello", encoding="utf-8")
    output_dir = tmp_path / "out"

    manager.dispatcher.submit(str(input_file), str(output_dir))
    with pytest.raises(QueueFullError):
        manager.dispatcher.submit(str(input_file), str(output_dir))


def test_recover_pending_jobs_on_startup(tmp_path, monkeypatch):
    """PENDING jobs from a previous session are re-enqueued on start()."""
    import pipeline.core.pipeline_manager as pm

    monkeypatch.setattr(pm, "load_config", lambda preset=None: _fake_config())
    monkeypatch.setattr(pm, "WorkerPool", DummyWorkerPool)
    monkeypatch.setattr(pm, "ResultReceiver", DummyResultReceiver)

    db_path = str(tmp_path / "jobs.db")

    # ── Session 1: create PENDING jobs, then "crash" (no start/stop) ──
    from pipeline.core.job_store import JobStore
    store1 = JobStore(db_path=db_path)
    id1 = store1.create_job("/in/1.pdf", "/out/1")
    id2 = store1.create_job("/in/2.pdf", "/out/2")

    # Also create a COMPLETED job — it should NOT be re-enqueued
    id3 = store1.create_job("/in/3.pdf", "/out/3")
    store1.update_status(id3, JobStatus.PROCESSING)
    store1.update_status(id3, JobStatus.COMPLETED)

    # ── Session 2: new PipelineManager re-opens the same DB ──
    manager = pm.PipelineManager(
        pipeline_preset="balanced",
        num_workers=1,
        db_path=db_path,
        queue_maxsize=10,
    )
    manager.start()

    # Drain the queue — should contain exactly the 2 PENDING payloads
    recovered_ids = []
    import queue
    while True:
        try:
            payload = manager.input_queue.get(timeout=0.5)
            if payload is not None:
                recovered_ids.append(payload.job_id)
        except queue.Empty:
            break

    assert id1 in recovered_ids
    assert id2 in recovered_ids
    assert id3 not in recovered_ids
    assert len(recovered_ids) == 2

    manager.stop()

