"""
Unit tests for pipeline.core.worker_pool module.
"""

import threading
import multiprocessing as mp
from pathlib import Path

import pytest

from configs.pipeline_config import PipelineConfig
from pipeline.core.queue import InputQueue, ResultQueue, JobPayload, JobResult
from pipeline.core.worker_pool import worker_func, WorkerPool


_dummy_state = {}


class DummyPipeline:
    def __init__(self, config):
        pipeline_section = config.get("pipeline")
        _dummy_state["kie_enabled"] = getattr(
            pipeline_section, "use_key_info_extraction", None
        )

    def process_document(self, input_path, output_dir):
        return {"markdown": f"content for {input_path}", "output_dir": str(output_dir)}


class FailingPipeline:
    def __init__(self, config):
        pass

    def process_document(self, input_path, output_dir):
        raise RuntimeError("boom")


def simple_worker(
    worker_id,
    pipeline_config,
    input_queue,
    result_queue,
    ready_event,
):
    ready_event.set()
    while True:
        payload = input_queue.get()
        if payload is None:
            break
        result_queue.put(
            JobResult(
                job_id=payload.job_id,
                status="success",
                output_dir=payload.output_dir,
                markdown_path=None,
                kie_config=payload.kie_config,
            )
        )


def no_ready_worker(
    worker_id,
    pipeline_config,
    input_queue,
    result_queue,
    ready_event,
):
    while True:
        payload = input_queue.get()
        if payload is None:
            break


def test_worker_func_initialization_sets_ready_event(monkeypatch):
    import pipeline.core.enhanced_core as enhanced_core

    monkeypatch.setattr(enhanced_core, "EnhancedPipeline", DummyPipeline)

    input_q = InputQueue(maxsize=5)
    result_q = ResultQueue()
    ready = mp.Event()
    config = {"pipeline": PipelineConfig(use_key_info_extraction=True)}

    t = threading.Thread(
        target=worker_func,
        args=(0, config, input_q, result_q, ready),
    )
    t.start()
    input_q.put(None)
    t.join(timeout=5.0)

    assert ready.is_set()


def test_worker_func_job_success_writes_markdown(tmp_path, monkeypatch):
    import pipeline.core.enhanced_core as enhanced_core

    monkeypatch.setattr(enhanced_core, "EnhancedPipeline", DummyPipeline)

    input_q = InputQueue(maxsize=5)
    result_q = ResultQueue()
    ready = mp.Event()
    config = {"pipeline": PipelineConfig(use_key_info_extraction=True)}

    output_dir = tmp_path / "out"
    payload = JobPayload(
        job_id="job-1",
        input_path=str(tmp_path / "doc.txt"),
        output_dir=str(output_dir),
        kie_config={"system_prompt": "x"},
    )

    t = threading.Thread(
        target=worker_func,
        args=(0, config, input_q, result_q, ready),
    )
    t.start()
    input_q.put(payload)
    input_q.put(None)

    result = result_q.get(timeout=2.0)
    t.join(timeout=5.0)

    assert result.status == "success"
    assert result.markdown_path is not None
    markdown_path = Path(result.markdown_path)
    assert markdown_path.exists()
    assert markdown_path.read_text(encoding="utf-8") == f"content for {payload.input_path}"


def test_worker_func_error_handling(monkeypatch):
    import pipeline.core.enhanced_core as enhanced_core

    monkeypatch.setattr(enhanced_core, "EnhancedPipeline", FailingPipeline)

    input_q = InputQueue(maxsize=5)
    result_q = ResultQueue()
    ready = mp.Event()
    config = {"pipeline": PipelineConfig(use_key_info_extraction=True)}

    payload = JobPayload(
        job_id="job-2",
        input_path="/tmp/doc.txt",
        output_dir="/tmp/out",
        kie_config=None,
    )

    t = threading.Thread(
        target=worker_func,
        args=(0, config, input_q, result_q, ready),
    )
    t.start()
    input_q.put(payload)
    input_q.put(None)

    result = result_q.get(timeout=2.0)
    t.join(timeout=5.0)

    assert result.status == "failed"
    assert "boom" in (result.error or "")


def test_worker_func_disables_kie(monkeypatch):
    import pipeline.core.enhanced_core as enhanced_core

    monkeypatch.setattr(enhanced_core, "EnhancedPipeline", DummyPipeline)

    input_q = InputQueue(maxsize=5)
    result_q = ResultQueue()
    ready = mp.Event()
    config = {"pipeline": PipelineConfig(use_key_info_extraction=True)}

    t = threading.Thread(
        target=worker_func,
        args=(0, config, input_q, result_q, ready),
    )
    t.start()
    input_q.put(None)
    t.join(timeout=5.0)

    assert _dummy_state.get("kie_enabled") is False


def test_worker_pool_start_stop_and_health():
    input_q = InputQueue(maxsize=5)
    result_q = ResultQueue()
    pool = WorkerPool(
        num_workers=2,
        pipeline_config={},
        input_queue=input_q,
        result_queue=result_q,
        worker_target=simple_worker,
    )

    pool.start(timeout=5.0)
    health = pool.health_check()
    assert health["total"] == 2
    assert health["alive"] == 2

    pool.stop(timeout=5.0)
    health_after = pool.health_check()
    assert health_after["total"] == 0


def test_worker_pool_single_worker_start():
    input_q = InputQueue(maxsize=5)
    result_q = ResultQueue()
    pool = WorkerPool(
        num_workers=1,
        pipeline_config={},
        input_queue=input_q,
        result_queue=result_q,
        worker_target=simple_worker,
    )

    pool.start(timeout=5.0)
    health = pool.health_check()
    assert health["total"] == 1
    assert health["alive"] == 1
    pool.stop(timeout=5.0)


def test_worker_pool_ready_timeout():
    input_q = InputQueue(maxsize=5)
    result_q = ResultQueue()
    pool = WorkerPool(
        num_workers=1,
        pipeline_config={},
        input_queue=input_q,
        result_queue=result_q,
        worker_target=no_ready_worker,
    )

    with pytest.raises(TimeoutError):
        pool.start(timeout=0.2)

    pool.stop(timeout=2.0)


def test_worker_func_sentinel_shutdown(monkeypatch):
    import pipeline.core.enhanced_core as enhanced_core

    monkeypatch.setattr(enhanced_core, "EnhancedPipeline", DummyPipeline)

    input_q = InputQueue(maxsize=5)
    result_q = ResultQueue()
    ready = mp.Event()
    config = {"pipeline": PipelineConfig(use_key_info_extraction=True)}

    t = threading.Thread(
        target=worker_func,
        args=(0, config, input_q, result_q, ready),
    )
    t.start()
    input_q.put(None)
    t.join(timeout=5.0)

    assert not t.is_alive()


def test_worker_pool_restart_dead(monkeypatch):
    input_q = InputQueue(maxsize=5)
    result_q = ResultQueue()
    pool = WorkerPool(
        num_workers=2,
        pipeline_config={},
        input_queue=input_q,
        result_queue=result_q,
        worker_target=simple_worker,
    )

    class FakeProc:
        def __init__(self, alive):
            self._alive = alive

        def is_alive(self):
            return self._alive

    pool._workers = [FakeProc(False), FakeProc(True)]
    pool._ready_events = [mp.Event(), mp.Event()]

    spawned = []

    def fake_spawn(index):
        spawned.append(index)
        pool._ready_events[index].set()

    monkeypatch.setattr(pool, "_spawn_worker", fake_spawn)

    info = pool.restart_dead(timeout=0.1)
    assert spawned == [0]
    assert info["restarted"] == [0]
