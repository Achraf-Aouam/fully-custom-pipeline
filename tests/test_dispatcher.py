"""
Unit tests for pipeline.core.dispatcher module.
"""

from pathlib import Path

import pytest

from pipeline.core.dispatcher import Dispatcher
from pipeline.core.job_store import JobStore, JobStatus
from pipeline.core.queue import InputQueue, JobPayload, QueueFullError


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "dispatcher_jobs.db")


@pytest.fixture
def store(db_path):
    return JobStore(db_path=db_path)


def test_submit_valid_input_creates_job_and_payload(tmp_path, store):
    input_file = tmp_path / "doc.txt"
    input_file.write_text("hello", encoding="utf-8")
    output_dir = tmp_path / "out"

    dispatcher = Dispatcher(store, InputQueue(maxsize=5))
    job_id = dispatcher.submit(str(input_file), str(output_dir))

    job = store.get_job(job_id)
    assert job is not None
    assert job.status == JobStatus.PENDING
    assert Path(job.input_path) == input_file.resolve()

    payload = dispatcher._queue.get(timeout=1.0)
    assert isinstance(payload, JobPayload)
    assert payload.job_id == job_id
    assert Path(payload.input_path) == input_file.resolve()
    assert Path(payload.output_dir) == output_dir.resolve()


def test_submit_invalid_path_raises(store):
    dispatcher = Dispatcher(store, InputQueue(maxsize=5))
    with pytest.raises(FileNotFoundError):
        dispatcher.submit("missing.pdf", "out")


def test_queue_full_raises_and_marks_failed(tmp_path, store):
    input_file = tmp_path / "doc.txt"
    input_file.write_text("hello", encoding="utf-8")
    output_dir = tmp_path / "out"

    input_queue = InputQueue(maxsize=1)
    input_queue.put(JobPayload("j1", "/in/a.pdf", "/out/j1"))

    dispatcher = Dispatcher(store, input_queue)
    with pytest.raises(QueueFullError):
        dispatcher.submit(str(input_file), str(output_dir))

    jobs = store.list_jobs()
    assert len(jobs) == 1
    assert jobs[0].status == JobStatus.FAILED


def test_kie_is_opt_in(tmp_path, store):
    input_file = tmp_path / "doc.txt"
    input_file.write_text("hello", encoding="utf-8")
    output_dir = tmp_path / "out"

    dispatcher = Dispatcher(store, InputQueue(maxsize=5))
    dispatcher.submit(str(input_file), str(output_dir), kie_config=None)

    payload = dispatcher._queue.get(timeout=1.0)
    assert payload.kie_config is None

    job = store.get_job(payload.job_id)
    assert job is not None
    assert job.kie_enabled is False


def test_invalid_kie_config_rejected(tmp_path, store):
    input_file = tmp_path / "doc.txt"
    input_file.write_text("hello", encoding="utf-8")
    output_dir = tmp_path / "out"

    dispatcher = Dispatcher(store, InputQueue(maxsize=5))
    with pytest.raises(ValueError):
        dispatcher.submit(
            str(input_file),
            str(output_dir),
            kie_config={"extraction_keys": "not-a-list"},
        )
