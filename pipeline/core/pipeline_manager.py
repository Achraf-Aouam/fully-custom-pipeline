"""
Pipeline manager orchestrator for the unified async pipeline.

Owns the Dispatcher, WorkerPool, and ResultReceiver, and manages lifecycle
startup/shutdown plus health monitoring.
"""

from __future__ import annotations

import threading
from typing import Any, Callable, Dict, Optional
import logging

from configs.config_loader import load_config
from pipeline.core.dispatcher import Dispatcher
from pipeline.core.worker_pool import WorkerPool
from pipeline.core.result_receiver import ResultReceiver
from pipeline.core.status_receiver import StatusReceiver
from pipeline.core.job_store import JobStore, JobStatus
from pipeline.core.queue import InputQueue, ResultQueue, StatusQueue, JobPayload, QueueFullError

logger = logging.getLogger(__name__)


class PipelineManager:
    def __init__(
        self,
        pipeline_preset: str = "high_quality",
        num_workers: int = 1,
        db_path: str = "output/pipeline_jobs.db",
        queue_maxsize: int = 100,
        on_broadcast: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        self.config = load_config(preset=pipeline_preset)
        self.global_kie_config = self.config["key_info"]
        if "pipeline" in self.config:
            self.config["pipeline"].use_key_info_extraction = False

        self.job_store = JobStore(db_path)
        self._input_queue = InputQueue(maxsize=queue_maxsize)
        self._result_queue = ResultQueue()
        self._status_queue = StatusQueue()

        self.dispatcher = Dispatcher(self.job_store, self._input_queue)
        self.worker_pool = WorkerPool(
            num_workers=num_workers,
            pipeline_config=self.config,
            input_queue=self._input_queue,
            result_queue=self._result_queue,
            status_queue=self._status_queue,
        )
        self.result_receiver = ResultReceiver(
            result_queue=self._result_queue,
            job_store=self.job_store,
            global_kie_config=self.global_kie_config,
            on_broadcast=on_broadcast,
        )
        self.status_receiver = StatusReceiver(
            status_queue=self._status_queue,
            job_store=self.job_store,
            on_broadcast=on_broadcast,
        )

        self._health_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    def start(self):
        self.status_receiver.start()
        self.worker_pool.start()
        self.result_receiver.start()
        self._start_health_monitor()
        self._recover_pending_jobs()

    def stop(self):
        self._stop_event.set()
        self.worker_pool.stop()
        self.result_receiver.stop()
        self.status_receiver.stop()
        if self._health_thread:
            self._health_thread.join(timeout=5.0)

    def _start_health_monitor(self):
        def monitor():
            while not self._stop_event.is_set():
                health = self.worker_pool.health_check()
                if health.get("dead_workers"):
                    try:
                        self.worker_pool.restart_dead()
                        logger.warning(
                            "Restarted dead workers: %s",
                            health.get("dead_workers"),
                        )
                    except Exception as exc:
                        logger.error("Failed to restart workers: %s", exc)

                if not self.result_receiver.is_alive and not self._stop_event.is_set():
                    try:
                        self.result_receiver.start()
                        logger.warning("ResultReceiver thread restarted")
                    except Exception as exc:
                        logger.error("Failed to restart ResultReceiver: %s", exc)

                if not self.status_receiver.is_alive and not self._stop_event.is_set():
                    try:
                        self.status_receiver.start()
                        logger.warning("StatusReceiver thread restarted")
                    except Exception as exc:
                        logger.error("Failed to restart StatusReceiver: %s", exc)

                stale = self.job_store.detect_stale_jobs(max_age_seconds=3600)
                for job_id in stale:
                    self.job_store.update_status(
                        job_id,
                        JobStatus.TIMED_OUT,
                        error="Job timed out",
                    )
                self._stop_event.wait(60.0)

        self._health_thread = threading.Thread(target=monitor, daemon=True)
        self._health_thread.start()

    def _recover_pending_jobs(self):
        """Re-enqueue PENDING jobs left over from a previous server session.

        On startup the in-memory InputQueue is empty, but the SQLite
        database may contain jobs that were PENDING when the server last
        shut down.  This method loads them (oldest-first) and pushes
        them back onto the InputQueue so workers can pick them up.
        """
        pending = self.job_store.get_pending_jobs()
        if not pending:
            return

        recovered = 0
        for job in pending:
            payload = JobPayload(
                job_id=job.id,
                input_path=job.input_path,
                output_dir=job.output_dir,
                kie_config=job.kie_config,
            )
            try:
                self._input_queue.put(payload)
                recovered += 1
            except QueueFullError:
                self.job_store.update_status(
                    job.id,
                    JobStatus.FAILED,
                    error="Queue full during startup recovery",
                )
                logger.error(
                    "Could not recover job %s: queue full", job.id
                )

        if recovered:
            logger.warning(
                "Recovered %d pending job(s) from previous session",
                recovered,
            )

    @property
    def queue_maxsize(self) -> int:
        return self._input_queue.maxsize

    @property
    def dispatcher(self) -> Dispatcher:
        return self._dispatcher

    @dispatcher.setter
    def dispatcher(self, value: Dispatcher) -> None:
        self._dispatcher = value

    @property
    def job_store(self) -> JobStore:
        return self._job_store

    @job_store.setter
    def job_store(self, value: JobStore) -> None:
        self._job_store = value

    @property
    def worker_pool(self) -> WorkerPool:
        return self._worker_pool

    @worker_pool.setter
    def worker_pool(self, value: WorkerPool) -> None:
        self._worker_pool = value

    @property
    def result_receiver(self) -> ResultReceiver:
        return self._result_receiver

    @result_receiver.setter
    def result_receiver(self, value: ResultReceiver) -> None:
        self._result_receiver = value

    @property
    def input_queue(self) -> InputQueue:
        return self._input_queue

    @property
    def result_queue(self) -> ResultQueue:
        return self._result_queue

    @property
    def status_queue(self) -> StatusQueue:
        return self._status_queue
