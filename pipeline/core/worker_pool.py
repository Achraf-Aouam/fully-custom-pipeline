"""
Worker pool for the unified async pipeline.

Spawns a fixed set of warm workers, each loading heavy models once and
processing jobs from the InputQueue. Workers emit JobResult objects into
the ResultQueue for the ResultReceiver to handle.
"""

from __future__ import annotations

import multiprocessing as mp
from pathlib import Path
from typing import Dict, Any, Optional, Callable

from pipeline.core.queue import (
    InputQueue,
    ResultQueue,
    StatusQueue,
    JobPayload,
    JobResult,
    JobEvent,
)


def _disable_kie_in_config(pipeline_config: Dict[str, Any]) -> None:
    if not isinstance(pipeline_config, dict):
        return
    if "pipeline" not in pipeline_config:
        return
    pipeline_section = pipeline_config["pipeline"]
    if hasattr(pipeline_section, "use_key_info_extraction"):
        pipeline_section.use_key_info_extraction = False
    elif isinstance(pipeline_section, dict):
        pipeline_section["use_key_info_extraction"] = False


def worker_func(
    worker_id: int,
    pipeline_config: Dict[str, Any],
    input_queue: InputQueue,
    result_queue: ResultQueue,
    ready_event: mp.Event,
    status_queue: Optional[StatusQueue] = None,
):
    """
    Worker process function. Processes jobs from input queue.
    
    Note: Single-writer architecture - workers do NOT access SQLite.
    All status updates are handled by the main process (Dispatcher/ResultReceiver).
    """
    from pipeline.core.enhanced_core import EnhancedPipeline

    _disable_kie_in_config(pipeline_config)
    pipeline = EnhancedPipeline(pipeline_config)

    ready_event.set()

    while True:
        payload: JobPayload = input_queue.get()
        if payload is None:
            break
        if status_queue is not None:
            try:
                status_queue.put(JobEvent(job_id=payload.job_id, event="started"))
            except Exception:
                pass

        try:
            result = pipeline.process_document(
                input_path=payload.input_path,
                output_dir=payload.output_dir,
            )

            if isinstance(result, dict) and result.get("success") is False:
                result_queue.put(
                    JobResult(
                        job_id=payload.job_id,
                        status="failed",
                        output_dir=payload.output_dir,
                        markdown_path=None,
                        kie_config=payload.kie_config,
                        error=result.get("error") or "Processing failed",
                    )
                )
                continue

            markdown_path: Optional[str] = None
            markdown_content = result.get("markdown")
            if markdown_content:
                output_dir = Path(payload.output_dir)
                output_dir.mkdir(parents=True, exist_ok=True)
                md_path = output_dir / "document.md"
                md_path.write_text(markdown_content, encoding="utf-8")
                markdown_path = str(md_path)

            result_queue.put(
                JobResult(
                    job_id=payload.job_id,
                    status="success",
                    output_dir=payload.output_dir,
                    markdown_path=markdown_path,
                    kie_config=payload.kie_config,
                    error=None,
                )
            )
        except Exception as exc:
            result_queue.put(
                JobResult(
                    job_id=payload.job_id,
                    status="failed",
                    output_dir=payload.output_dir,
                    markdown_path=None,
                    kie_config=payload.kie_config,
                    error=str(exc),
                )
            )


class WorkerPool:
    def __init__(
        self,
        num_workers: int,
        pipeline_config: Dict[str, Any],
        input_queue: InputQueue,
        result_queue: ResultQueue,
        status_queue: Optional[StatusQueue] = None,
        worker_target: Optional[Callable[..., Any]] = None,
    ):
        self._num_workers = max(1, num_workers)
        self._config = pipeline_config
        self._input_queue = input_queue
        self._result_queue = result_queue
        self._status_queue = status_queue
        self._worker_target = worker_target or worker_func
        self._workers: list[mp.Process] = []
        self._ready_events: list[mp.Event] = []

    def _spawn_worker(self, index: int) -> mp.Event:
        ready = mp.Event()
        args = (
            index,
            self._config,
            self._input_queue,
            self._result_queue,
            ready,
        )
        if self._status_queue is not None:
            args = args + (self._status_queue,)
        proc = mp.Process(
            target=self._worker_target,
            args=args,
            daemon=True,
        )
        proc.start()
        if index < len(self._workers):
            self._workers[index] = proc
            self._ready_events[index] = ready
        else:
            self._workers.append(proc)
            self._ready_events.append(ready)
        return ready

    def start(self, timeout: float = 120.0):
        for i in range(self._num_workers):
            self._spawn_worker(i)

        for i, ready in enumerate(self._ready_events[: self._num_workers]):
            if not ready.wait(timeout=timeout):
                self.stop(timeout=5.0)
                raise TimeoutError(f"Worker {i} failed to initialize")

    def stop(self, timeout: float = 30.0):
        for _ in self._workers:
            self._input_queue.put(None)
        for w in self._workers:
            w.join(timeout=timeout)
            if w.is_alive():
                w.terminate()
        self._workers.clear()
        self._ready_events.clear()

    def health_check(self) -> Dict[str, Any]:
        alive = sum(1 for w in self._workers if w.is_alive())
        dead = [i for i, w in enumerate(self._workers) if not w.is_alive()]
        return {"total": len(self._workers), "alive": alive, "dead_workers": dead}

    def restart_dead(self, timeout: float = 120.0) -> Dict[str, Any]:
        dead = [i for i, w in enumerate(self._workers) if not w.is_alive()]
        restarted = []
        for i in dead:
            self._spawn_worker(i)
            restarted.append(i)

        for i in restarted:
            if not self._ready_events[i].wait(timeout=timeout):
                raise TimeoutError(f"Worker {i} failed to reinitialize")

        return {"requested": len(dead), "restarted": restarted}
