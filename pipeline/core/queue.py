"""
Queue infrastructure for the unified async pipeline.

Provides bounded InputQueue (Dispatcher → Workers) and unbounded
ResultQueue (Workers → ResultReceiver). All payloads are lightweight
dataclasses carrying references (paths), never binary data.

Used by:
  - Dispatcher (Phase 1): puts JobPayload onto InputQueue
  - WorkerPool (Phase 1): gets JobPayload from InputQueue,
                           puts JobResult onto ResultQueue
  - ResultReceiver (Phase 1): gets JobResult from ResultQueue
"""

import multiprocessing as mp
import queue  # for queue.Full and queue.Empty exceptions
from dataclasses import dataclass
from typing import Optional, Dict, Any


# ─── Data Classes ───────────────────────────────────────────────────


@dataclass
class JobPayload:
    """
    Lightweight reference pushed to InputQueue by the Dispatcher.

    Contains everything a Worker needs to process a document:
    - Where to find the input file (path, not bytes)
    - Where to write output files (path)
    - Per-job KIE config (passed through to ResultReceiver via JobResult)

    This dataclass must remain pickle-safe for multiprocessing.Queue.
    Do NOT add file handles, model objects, or large binary data.

    Fields:
        job_id:      UUID string — unique identifier for this job
        input_path:  Absolute path to the input file on disk
        output_dir:  Absolute path to the output directory for this job
        kie_config:  Per-job KIE extraction config (prompt, keys, regex, etc.)
                     Carried through the Worker → ResultQueue → ResultReceiver
                     so the ResultReceiver can run KIE with this job's config.
                     None means use the generic default.
    """
    job_id: str
    input_path: str
    output_dir: str
    kie_config: Optional[Dict[str, Any]] = None


@dataclass
class JobResult:
    """
    Result pushed to ResultQueue by a Worker after processing.

    Contains the outcome of document processing (OCR, layout, table,
    markdown) — but NOT the KIE extraction. KIE runs in the
    ResultReceiver with per-job config.

    Fields:
        job_id:         UUID string — matches the original JobPayload.job_id
        status:         "success" or "failed" — worker-level outcome
        output_dir:     Absolute path where output files were written
        markdown_path:  Absolute path to the generated markdown file
                        (None if processing failed)
        kie_config:     Passed through from JobPayload for the ResultReceiver
                        to use when running per-job KIE extraction
        error:          Error message if status == "failed", None otherwise
    """
    job_id: str
    status: str              # "success" | "failed"
    output_dir: str
    markdown_path: Optional[str] = None
    kie_config: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


@dataclass
class JobEvent:
    """
    Lightweight status event emitted by workers.

    Fields:
        job_id: UUID string — matches the original JobPayload.job_id
        event:  Event name (e.g., "started")
    """
    job_id: str
    event: str


# ─── Exceptions ─────────────────────────────────────────────────────


class QueueFullError(Exception):
    """
    Raised when the InputQueue is at capacity and cannot accept more jobs.

    The Dispatcher catches this and propagates it to the API layer,
    which converts it to HTTP 503 Service Unavailable. Clients should
    retry with exponential backoff.

    Attributes:
        maxsize:  The maximum capacity of the queue
        message:  Human-readable error message
    """

    def __init__(self, maxsize: int, message: Optional[str] = None):
        self.maxsize = maxsize
        self.message = message or (
            f"Input queue is full (capacity: {maxsize}). "
            "Server is overloaded — try again later."
        )
        super().__init__(self.message)


# ─── Queue Wrappers ─────────────────────────────────────────────────


class InputQueue:
    """
    Bounded queue for distributing jobs from the Dispatcher to Workers.

    Wraps multiprocessing.Queue with a fixed maxsize to provide
    backpressure. When the queue is full, put() raises QueueFullError
    instead of blocking indefinitely — this lets the API return 503
    immediately rather than hanging.

    The sentinel value None is used to signal worker shutdown:
        input_queue.put(None)  # tells one worker to exit its loop

    Lifecycle:
        1. Created by PipelineManager at startup
        2. Dispatcher calls put() to enqueue jobs
        3. Workers call get() in their main loop (blocks until work)
        4. PipelineManager sends N sentinels on shutdown (one per worker)

    Thread/Process Safety:
        multiprocessing.Queue is safe for multi-producer, multi-consumer
        use across processes. This wrapper adds no additional state that
        would require locking.
    """

    def __init__(self, maxsize: int = 100):
        """
        Initialize a bounded input queue.

        Args:
            maxsize: Maximum number of items the queue can hold.
                     Default 100 provides reasonable backpressure for
                     a single-server deployment. Configurable via
                     PIPELINE_QUEUE_MAXSIZE env var in production.
        """
        if maxsize < 1:
            raise ValueError(f"maxsize must be >= 1, got {maxsize}")
        self._queue: mp.Queue = mp.Queue(maxsize=maxsize)
        self._maxsize = maxsize

    def put(self, payload: Optional[JobPayload], timeout: float = 1.0) -> None:
        """
        Enqueue a job payload for worker consumption.

        Args:
            payload: A JobPayload to enqueue, or None as a shutdown sentinel.
            timeout: Seconds to wait before raising QueueFullError.
                     Default 1.0s is short enough to keep the API responsive.

        Raises:
            QueueFullError: If the queue is full after timeout seconds.
        """
        try:
            self._queue.put(payload, block=True, timeout=timeout)
        except queue.Full:
            raise QueueFullError(self._maxsize)

    def get(self, timeout: Optional[float] = None) -> Optional[JobPayload]:
        """
        Dequeue the next job payload. Blocks until available.

        Args:
            timeout: Optional seconds to wait. None = block forever.
                     Workers use None (block forever waiting for work).
                     Shutdown code may use a short timeout to drain.

        Returns:
            JobPayload if work is available, None if sentinel received.

        Raises:
            queue.Empty: If timeout expires with no item available.
        """
        if timeout is not None:
            return self._queue.get(block=True, timeout=timeout)
        return self._queue.get(block=True)

    def qsize(self) -> int:
        """
        Approximate number of items in the queue.

        WARNING: This is unreliable for synchronization decisions.
        On macOS, qsize() raises NotImplementedError. Use only for
        monitoring/display (e.g., API /queue/stats endpoint).
        """
        try:
            return self._queue.qsize()
        except NotImplementedError:
            return -1  # macOS doesn't support qsize

    @property
    def maxsize(self) -> int:
        """The maximum capacity of this queue."""
        return self._maxsize


class ResultQueue:
    """
    Unbounded queue for results flowing from Workers to ResultReceiver.

    Unlike InputQueue, this queue has no size limit. Workers must always
    be able to post results — if a worker blocks waiting to post, it
    can't process the next job, stalling the pipeline.

    Lifecycle:
        1. Created by PipelineManager at startup
        2. Workers call put() after processing each job
        3. ResultReceiver calls get() in its daemon thread loop
        4. ResultReceiver handles each result (KIE, status update, webhook)

    Thread/Process Safety:
        Same guarantees as InputQueue — mp.Queue is multi-producer safe.
    """

    def __init__(self):
        """Initialize an unbounded result queue."""
        self._queue: mp.Queue = mp.Queue()  # No maxsize = unbounded

    def put(self, result: JobResult) -> None:
        """
        Post a job result from a worker process.

        This should never block (unbounded queue). If it does,
        something is seriously wrong with the system.

        Args:
            result: The JobResult from processing a document.
        """
        self._queue.put(result)

    def get(self, timeout: Optional[float] = None) -> JobResult:
        """
        Retrieve the next result. Blocks until available.

        Args:
            timeout: Optional seconds to wait. The ResultReceiver uses
                     a short timeout (e.g., 1.0s) so it can periodically
                     check its stop_event and exit cleanly on shutdown.

        Returns:
            JobResult from a worker.

        Raises:
            queue.Empty: If timeout expires with no result available.
        """
        if timeout is not None:
            return self._queue.get(block=True, timeout=timeout)
        return self._queue.get(block=True)


class StatusQueue:
    """
    Unbounded queue for lightweight status events from workers.

    Workers emit JobEvent messages (e.g., "started") so the main process
    can update JobStore status transitions without accessing SQLite
    from worker processes.
    """

    def __init__(self):
        self._queue: mp.Queue = mp.Queue()

    def put(self, event: JobEvent) -> None:
        self._queue.put(event)

    def get(self, timeout: Optional[float] = None) -> JobEvent:
        if timeout is not None:
            return self._queue.get(block=True, timeout=timeout)
        return self._queue.get(block=True)
