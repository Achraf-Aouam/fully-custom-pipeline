"""
Status receiver for worker lifecycle events.

Consumes JobEvent items from the StatusQueue and updates job status
in SQLite. This keeps the single-writer architecture while allowing
workers to signal when they actually start processing a job.
"""

from __future__ import annotations

import queue
import threading
from typing import Any, Callable, Dict, Optional

from pipeline.core.queue import StatusQueue, JobEvent
from pipeline.core.job_store import JobStore, JobStatus


class StatusReceiver:
    def __init__(
        self,
        status_queue: StatusQueue,
        job_store: JobStore,
        on_broadcast: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        self._queue = status_queue
        self._store = job_store
        self._on_broadcast = on_broadcast
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5.0)

    @property
    def is_alive(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def _run_loop(self):
        while not self._stop_event.is_set():
            try:
                event: JobEvent = self._queue.get(timeout=1.0)
            except queue.Empty:
                continue
            except Exception:
                continue
            self._handle_event(event)

    def _handle_event(self, event: JobEvent) -> None:
        if event.event != "started":
            return
        job = self._store.get_job(event.job_id)
        if not job:
            return
        if job.status != JobStatus.PENDING:
            return
        self._store.update_status(event.job_id, JobStatus.PROCESSING)
        self._broadcast_status(event.job_id, JobStatus.PROCESSING)

    def _broadcast_status(self, job_id: str, status: JobStatus) -> None:
        if not self._on_broadcast:
            return
        try:
            self._on_broadcast({
                "event": "job_status_changed",
                "job_id": job_id,
                "status": status.value,
            })
            stats = self._store.queue_stats()
            self._on_broadcast({
                "event": "queue_stats_updated",
                "pending_count": stats.get("pending_count", 0),
                "processing_count": stats.get("processing_count", 0),
                "completed_count": stats.get("completed_count", 0),
            })
        except Exception:
            pass
