# Unified Async Pipeline Architecture

> **Document status:** `implemented design`
> **State:** historical architecture plan whose main rollout is now implemented
> **Use this for:** architectural rationale and original migration framing
> **Do not use this as:** the current live API/storage contract
> **Current sources of truth:** [`docs/API_SPECIFICATION.md`](./API_SPECIFICATION.md), [`pipeline/api/main.py`](../pipeline/api/main.py), [`pipeline/storage`](../pipeline/storage)

> **Date:** February 9, 2026
> **Status:** Pre-Implementation Planning
> **Supersedes:** `Async_Pipeline_Architecture.md`, `GPT-prototype.md`

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Design Principles](#2-design-principles)
3. [Architectural Planes](#3-architectural-planes)
4. [Current State (What Exists Today)](#4-current-state-what-exists-today)
5. [Target Architecture](#5-target-architecture)
6. [Core Components — Detailed Design](#6-core-components--detailed-design)
   - 6.1 [The Dispatcher (Producer)](#61-the-dispatcher-producer)
   - 6.2 [The Worker Pool (Consumers)](#62-the-worker-pool-consumers)
   - 6.3 [The Result Receiver (Sink)](#63-the-result-receiver-sink)
   - 6.4 [The Job Store (SQLite)](#64-the-job-store-sqlite)
   - 6.5 [The KIE Service (Per-Job Config)](#65-the-kie-service-per-job-config)
7. [Per-Job KIE Configuration — Deep Dive](#7-per-job-kie-configuration--deep-dive)
8. [Data Flow — End to End](#8-data-flow--end-to-end)
9. [Communication Model](#9-communication-model)
10. [Job Lifecycle & State Machine](#10-job-lifecycle--state-machine)
11. [Queue Design](#11-queue-design)
12. [API Design (FastAPI)](#12-api-design-fastapi)
13. [Client Integration (CLI, TUI, Web UI)](#13-client-integration-cli-tui-web-ui)
14. [Configuration Architecture](#14-configuration-architecture)
15. [Implementation Challenges & Solutions](#15-implementation-challenges--solutions)
16. [Migration Plan (Phased)](#16-migration-plan-phased)
17. [File-Level Refactoring Map](#17-file-level-refactoring-map)
18. [Anti-Patterns to Avoid](#18-anti-patterns-to-avoid)

---

## 1. Executive Summary

This document defines the **single authoritative architecture** for evolving the document processing pipeline from its current mixed-mode design (serial/multiprocess/interactive with ad-hoc IPC) into a **Unified Loosely Coupled Architecture** with:

- **One API** as the single source of truth — all clients (CLI, TUI, Web UI) talk to it via HTTP
- **A central Dispatcher** that accepts jobs and manages a persistent queue
- **A fixed warm Worker Pool** that processes documents (OCR, layout, tables, markdown)
- **A dedicated Result Receiver** that handles post-processing, status updates, and callbacks
- **Per-job KIE configuration** so different clients can use different prompts, regex patterns, and extraction targets — while workers share the same heavy model config
- **SQLite** for persistent job state (replacing JSON file persistence)
- **No ad-hoc IPC** — no pipes, no shared memory, no subprocess stdin/stdout for business logic

### Key Use Case

```
User A (Web UI):
  → Uploads invoice.pdf with KIE config: prompt="extract invoice fields", keys=["invoice_no", "total"]
  → Sees: "Your document: Position #5 (PENDING)"
  → Queue updates in real-time: #4... #3... #2... #1...
  → Status changes: PROCESSING → KIE_RUNNING → COMPLETED ✓
  → Downloads: key_info.json with extracted fields

User B (CLI):
  → Submits contract.pdf with KIE config: prompt="extract contract parties", keys=["party_a", "party_b"]
  → Both jobs processed by the SAME worker pool
  → Each job's KIE step uses ITS OWN prompt and extraction config
```

---

## 2. Design Principles

### 2.1 Core Rules

| #   | Principle                                                             | Rationale                                                                                                                                |
| --- | --------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | **Single API, multiple clients**                                      | CLI, TUI, and Web UI all communicate via HTTP to the FastAPI server. No direct library calls, no subprocess IPC for business logic.      |
| 2   | **No ad-hoc IPC**                                                     | No pipes, shared memory, or custom sockets between components. Use message queues + a shared state store.                                |
| 3   | **Pass references, not data**                                         | Queues carry job IDs and file paths, not image arrays or PDF bytes. Workers read from disk, write artifacts to disk.                     |
| 4   | **Queues move work, databases describe reality, APIs expose reality** | The mental model that governs all design decisions.                                                                                      |
| 5   | **Static worker config, dynamic KIE config**                          | Workers load heavy models (OCR, layout, table) once at startup. KIE (LLM calls) receives extraction config per-job via the task payload. |
| 6   | **Persistence is a requirement, not an optimization**                 | Jobs survive crashes. Use SQLite with WAL mode.                                                                                          |
| 7   | **Fixed warm pool, no dynamic scaling**                               | On Windows, `multiprocessing.spawn` is expensive. Start N workers at launch, keep them alive.                                            |

### 2.2 What This Architecture Enables

- **Non-blocking API/UI**: The main thread (API/TUI) is never blocked by processing
- **Queue introspection**: Query the status and position of pending/processing jobs
- **Scalability**: Toggle between 1 worker (serial) and N workers (parallel) without code changes
- **Per-job KIE**: Different clients use different prompts, regex patterns, extraction targets
- **Crash recovery**: Stale `PROCESSING` jobs are detected and marked `FAILED` on restart
- **Observable system**: Real-time progress via polling or WebSocket (future)

---

## 3. Architectural Planes

The system has **three distinct planes** that must not be mixed:

```
┌─────────────────────────────────────────────────────────────────┐
│                     CONTROL PLANE                                │
│  Submit jobs, query status, manage configs, view queue           │
│  Clients: CLI, TUI, Web UI → all via HTTP to FastAPI             │
├─────────────────────────────────────────────────────────────────┤
│                     EXECUTION PLANE                              │
│  Workers doing GPU/CPU work: OCR, Layout, Tables, Markdown       │
│  KIE (LLM calls) with per-job config                             │
│  No direct client communication — only queue ↔ state store       │
├─────────────────────────────────────────────────────────────────┤
│                     DATA PLANE                                   │
│  PDFs, intermediate images, output markdown, key_info.json       │
│  Stored on disk, referenced by path in queue messages            │
└─────────────────────────────────────────────────────────────────┘
```

**Rule:** Components in one plane never reach into another plane's internals. Workers don't push WebSocket updates. The API doesn't load OCR models. Clients don't read job files directly.

---

## 4. Current State (What Exists Today)

### 4.1 Architecture Summary

```
pipeline/
├── main.py              # CLI entry point — dispatches to modes
├── cli.py               # Argument parsing
├── api/
│   ├── main.py          # FastAPI app (separate entry point via run_api.py)
│   └── models.py        # Pydantic request/response models
├── modes/
│   ├── serial.py        # Single-file sequential processing
│   ├── auto.py          # Continuous directory polling
│   └── interactive.py   # REPL with session management
├── core/
│   ├── enhanced_core.py # EnhancedPipeline — main orchestrator (loads ALL models)
│   ├── mp_handler.py    # ProcessManager + BatchKIEManager + worker_func
│   └── job_manager.py   # Job dataclass + JSON file persistence
├── stages/
│   ├── key_info_extractor.py  # LLM-based KIE (regex → prompt → LLM → parse)
│   ├── markdown_generator.py  # Detections → Markdown
│   └── ...                    # Layout postprocessing, reading order, etc.
├── interactive/
│   ├── session_manager.py     # Staged config changes
│   ├── command_handler.py     # /preset, /param, /apply commands
│   └── input_controller.py   # stdin blocking during processing
├── tui/
│   ├── app.py           # Textual UI — wraps CLI as subprocess (stdin/stdout IPC)
│   ├── bridge.py        # Subprocess management
│   └── widgets/         # ConfigTree, JobTable, etc.
└── utils/               # Logging, IO, CSV utilities
```

### 4.2 Current Problems

| Problem                                  | Where                                                                                                    | Impact                                                                          |
| ---------------------------------------- | -------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| **Ad-hoc IPC everywhere**                | TUI↔CLI via subprocess stdin/stdout; ProcessManager↔Workers via mp.Queue; API has its own globals        | Fragile, hard to debug, inconsistent behavior across modes                      |
| **No per-job KIE config**                | `KeyInfoExtractor` initialized once with a static `KeyInfoConfig`                                        | All jobs forced to use the same prompt/regex/extraction targets                 |
| **JSON file persistence**                | `job_manager.py` writes/reads `jobs.json` atomically                                                     | Not concurrent-safe under load, no WAL, no indexing                             |
| **Duplicate orchestration paths**        | Serial mode creates its own `EnhancedPipeline`; API creates `ProcessManager`; Interactive creates either | 3+ different code paths for the same processing logic                           |
| **KIE batching tightly coupled**         | `BatchKIEManager` in `mp_handler.py` uses `ThreadPoolExecutor` with a shared `KeyInfoExtractor`          | Can't support per-job KIE configs; batching logic mixed with process management |
| **TUI uses subprocess IPC**              | `bridge.py` parses CLI stdout text output for state                                                      | Heuristic-based, fragile, can't support rich state queries                      |
| **Config is a process-global singleton** | `EnhancedPipeline.__init__` receives one config dict                                                     | Can't vary config per job without re-initialization                             |

### 4.3 Current KIE Flow (What Changes)

```
CURRENT (Static Config):

  At startup:
    config = load_config(preset="high_quality")
    pipeline = EnhancedPipeline(config)
    # OR
    process_manager = ProcessManager(config, ...)

  Single-process mode:
    pipeline.process(file)
      → pipeline._extract_key_info(markdown)
        → KeyInfoExtractor(config.key_info).process(markdown)
          → regex_extract(config.regex_patterns)
          → build_prompt(config.extraction_keys, config.system_prompt, ...)
          → llm_call(config.llm_base_url, prompt)
          → parse_json + post_process

  Multi-process mode:
    worker_func: KIE DISABLED in workers
    main process: BatchKIEManager collects markdowns
      → ThreadPoolExecutor: KeyInfoExtractor(SAME config).process(markdown)
      → ALL documents use the SAME prompt, SAME keys, SAME regex

  Problem: User A wants to extract invoice fields, User B wants to extract
           contract parties. Impossible with current design.
```

---

## 5. Target Architecture

### 5.1 High-Level View

```
┌──────────────────────────────────────────────────────────────────────┐
│                         CLIENTS (Control Plane)                       │
│                                                                       │
│  ┌─────────┐    ┌─────────┐    ┌─────────┐    ┌──────────────────┐   │
│  │   CLI   │    │   TUI   │    │ Web UI  │    │ External System  │   │
│  │ (httpx) │    │(Textual │    │ (React/ │    │  (webhook sub)   │   │
│  │         │    │ +httpx) │    │  Vue)   │    │                  │   │
│  └────┬────┘    └────┬────┘    └────┬────┘    └────────┬─────────┘   │
│       │              │              │                   │             │
│       └──────────────┴──────────────┴───────────────────┘             │
│                              │ HTTP only                              │
│                              ▼                                        │
├──────────────────────────────────────────────────────────────────────┤
│                       FASTAPI SERVER (Control Plane)                  │
│                                                                       │
│  ┌────────────────────────────────────────────────────────────────┐   │
│  │  POST /jobs          → Dispatcher.submit()                     │   │
│  │  GET  /jobs/{id}     → JobStore.get() + queue position         │   │
│  │  GET  /jobs          → JobStore.list()                         │   │
│  │  GET  /queue/stats   → JobStore.queue_stats()                  │   │
│  │  GET  /config/presets → ConfigLoader.list_presets()             │   │
│  │  GET  /config/kie-templates → list saved KIE configs           │   │
│  │  POST /config/kie-templates → save a new KIE template          │   │
│  │  WS   /ws            → WebSocket (future Phase 2)              │   │
│  └────────────────────────────────────────────────────────────────┘   │
│                              │                                        │
├──────────────────────────────┼────────────────────────────────────────┤
│                    PIPELINE MANAGER (Orchestration Layer)              │
│                              │                                        │
│  ┌───────────────┐   ┌──────▼───────┐   ┌─────────────────────────┐  │
│  │   Dispatcher  │   │   Job Store  │   │    Result Receiver      │  │
│  │               │──▶│   (SQLite)   │◀──│                         │  │
│  │ - validate    │   │              │   │ - update job status     │  │
│  │ - create job  │   │ - WAL mode   │   │ - run KIE (per-job)    │  │
│  │ - enqueue     │   │ - crash-safe │   │ - fire webhooks        │  │
│  └───────┬───────┘   └──────────────┘   └──────────▲──────────────┘  │
│          │                                          │                 │
│    ┌─────▼─────┐                            ┌───────┴────────┐       │
│    │  Input    │                            │   Result       │       │
│    │  Queue    │                            │   Queue        │       │
│    │ (bounded) │                            │                │       │
│    └─────┬─────┘                            └───────▲────────┘       │
│          │                                          │                 │
├──────────┼──────────────────────────────────────────┼─────────────────┤
│          │         EXECUTION PLANE                   │                 │
│          │                                          │                 │
│  ┌───────▼──────────────────────────────────────────┴──────────────┐  │
│  │                     WORKER POOL (N processes)                    │  │
│  │                                                                  │  │
│  │  ┌─────────────────┐  ┌─────────────────┐  ┌────────────────┐   │  │
│  │  │   Worker 1      │  │   Worker 2      │  │   Worker N     │   │  │
│  │  │ ┌─────────────┐ │  │ ┌─────────────┐ │  │ ┌────────────┐ │   │  │
│  │  │ │InputLoader  │ │  │ │InputLoader  │ │  │ │InputLoader │ │   │  │
│  │  │ │ImgProcessor │ │  │ │ImgProcessor │ │  │ │ImgProcessor│ │   │  │
│  │  │ │LayoutExec   │ │  │ │LayoutExec   │ │  │ │LayoutExec  │ │   │  │
│  │  │ │OCRExecutor  │ │  │ │OCRExecutor  │ │  │ │OCRExecutor │ │   │  │
│  │  │ │TableExec    │ │  │ │TableExec    │ │  │ │TableExec   │ │   │  │
│  │  │ │MarkdownGen  │ │  │ │MarkdownGen  │ │  │ │MarkdownGen │ │   │  │
│  │  │ └─────────────┘ │  │ └─────────────┘ │  │ └────────────┘ │   │  │
│  │  │ NO KIE HERE     │  │ NO KIE HERE     │  │ NO KIE HERE    │   │  │
│  │  └─────────────────┘  └─────────────────┘  └────────────────┘   │  │
│  └──────────────────────────────────────────────────────────────────┘  │
│                                                                       │
└──────────────────────────────────────────────────────────────────────┘
```

### 5.2 Why This Design

| Decision             | Rationale                                                                                                                                                                                            |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Workers have NO KIE  | KIE is an HTTP call to a local LLM server. It doesn't need GPU models loaded in the worker. Running it in the Result Receiver (main process) allows per-job config without worker re-initialization. |
| SQLite with WAL      | Concurrent reads + one writer. Crash-safe. No extra infra. Single-server deployment.                                                                                                                 |
| Bounded input queue  | Prevents memory explosion if API accepts thousands of documents. Returns 503 if full.                                                                                                                |
| Fixed worker pool    | Windows `spawn` overhead makes dynamic scaling impractical. Start N workers, keep them warm.                                                                                                         |
| All clients via HTTP | Eliminates all ad-hoc IPC. TUI becomes just another API client with a rich UI.                                                                                                                       |

---

## 6. Core Components — Detailed Design

### 6.1 The Dispatcher (Producer)

**Location:** `pipeline/core/dispatcher.py` (NEW FILE)

**Responsibility:** Accepts document requests from the API layer, validates input, creates a persistent job record, and enqueues a lightweight job reference.

```python
# pipeline/core/dispatcher.py

from pathlib import Path
from typing import Optional, Dict, Any
from pipeline.core.job_store import JobStore, JobStatus
from pipeline.core.queue import InputQueue, JobPayload

class Dispatcher:
    """
    Validates input, creates job records, and enqueues work.

    This is the ONLY component that writes PENDING jobs to the store
    and pushes to the input queue. The API layer calls this — never
    the queue or store directly.
    """

    def __init__(self, job_store: JobStore, input_queue: InputQueue):
        self._store = job_store
        self._queue = input_queue

    def submit(
        self,
        input_path: str,
        output_dir: str,
        source: str = "api",              # "api" | "cli" | "tui"
        kie_config: Optional[Dict[str, Any]] = None,
        webhook_url: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Submit a document for processing.

        Args:
            input_path:  Absolute path to the input file (already saved to disk)
            output_dir:  Absolute path to the output directory for this job
            source:      Which client submitted this job
            kie_config:  Per-job KIE extraction config (prompt, keys, regex, etc.)
                         If None, uses a generic "extract all info" default
            webhook_url: Optional URL to POST results to on completion
            metadata:    Arbitrary client metadata (preserved, not interpreted)

        Returns:
            job_id (str) — UUID for the created job

        Raises:
            FileNotFoundError: If input_path doesn't exist
            QueueFullError:    If input queue is at capacity (triggers 503)
        """
        # 1. Validate input exists on disk
        if not Path(input_path).exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")

        # 2. Apply KIE defaults if not provided
        if kie_config is None:
            kie_config = {
                "system_prompt": "You are a data extraction assistant...",
                "extraction_keys": [],       # empty = let LLM decide
                "regex_patterns": {},
                "regex_descriptions": {},
                "validation_rules": {},
            }

        # 3. Create persistent job record (status = PENDING)
        job_id = self._store.create_job(
            input_path=input_path,
            output_dir=output_dir,
            source=source,
            kie_config=kie_config,
            webhook_url=webhook_url,
            metadata=metadata or {},
        )

        # 4. Enqueue lightweight reference (NOT the file data)
        payload = JobPayload(
            job_id=job_id,
            input_path=input_path,
            output_dir=output_dir,
            kie_config=kie_config,
        )
        self._queue.put(payload)  # Raises QueueFullError if bounded queue is full

        return job_id

    @property
    def queue_size(self) -> int:
        """Current number of items in the input queue."""
        return self._queue.qsize()
```

**Key design points:**

- The Dispatcher is the **only writer of PENDING jobs**
- It validates before enqueuing — no invalid jobs enter the system
- `kie_config` travels with the job payload through the queue to the Result Receiver
- File data is NEVER put in the queue — only paths (references)

---

### 6.2 The Worker Pool (Consumers)

**Location:** `pipeline/core/worker_pool.py` (NEW FILE, replaces parts of `mp_handler.py`)

**Responsibility:** A pool of N persistent worker processes. Each worker loads OCR, layout, and table models once at startup (warm start) and processes jobs from the input queue indefinitely.

```python
# pipeline/core/worker_pool.py

import multiprocessing as mp
from typing import Dict, Any
from pipeline.core.queue import InputQueue, ResultQueue, JobPayload, JobResult

def worker_func(
    worker_id: int,
    pipeline_config: Dict[str, Any],   # Static — OCR, layout, table, markdown config
    input_queue: InputQueue,
    result_queue: ResultQueue,
    ready_event: mp.Event,
):
    """
    Long-running worker process.

    1. Initializes EnhancedPipeline with static config (NO KIE — KIE disabled)
    2. Signals ready
    3. Loops: pull job from input_queue → process → push result to result_queue
    4. Exits on sentinel (None)

    IMPORTANT: Workers do NOT run KIE. They produce markdown output only.
    KIE is handled by the Result Receiver with per-job config.
    """
    from pipeline.core.enhanced_core import EnhancedPipeline

    # Force KIE off in workers — it runs in the Result Receiver
    pipeline_config["pipeline"].use_key_info_extraction = False

    pipeline = EnhancedPipeline(pipeline_config)
    ready_event.set()

    while True:
        payload: JobPayload = input_queue.get()  # Blocks until work available

        if payload is None:  # Sentinel — shutdown signal
            break

        try:
            result = pipeline.process(
                input_path=payload.input_path,
                output_dir=payload.output_dir,
            )
            result_queue.put(JobResult(
                job_id=payload.job_id,
                status="success",
                output_dir=payload.output_dir,
                markdown_path=result.get("markdown_path"),
                kie_config=payload.kie_config,  # Pass through for Result Receiver
                error=None,
            ))
        except Exception as e:
            result_queue.put(JobResult(
                job_id=payload.job_id,
                status="failed",
                output_dir=payload.output_dir,
                markdown_path=None,
                kie_config=payload.kie_config,
                error=str(e),
            ))


class WorkerPool:
    """
    Manages a fixed pool of N warm worker processes.

    Workers are started once and kept alive for the lifetime of the
    application. To change pool size, the entire pool must be
    drained and restarted.
    """

    def __init__(
        self,
        num_workers: int,
        pipeline_config: Dict[str, Any],
        input_queue: InputQueue,
        result_queue: ResultQueue,
    ):
        self._num_workers = max(1, num_workers)
        self._config = pipeline_config
        self._input_queue = input_queue
        self._result_queue = result_queue
        self._workers = []
        self._ready_events = []

    def start(self, timeout: float = 120.0):
        """
        Spawn all worker processes and wait for them to be ready.

        Args:
            timeout: Max seconds to wait for each worker to signal ready.
                     Workers load large models so this may take a while.

        Raises:
            TimeoutError: If a worker doesn't signal ready within timeout.
        """
        for i in range(self._num_workers):
            ready = mp.Event()
            p = mp.Process(
                target=worker_func,
                args=(i, self._config, self._input_queue, self._result_queue, ready),
                daemon=True,
            )
            p.start()
            self._workers.append(p)
            self._ready_events.append(ready)

        # Wait for all workers to finish model loading
        for i, (worker, ready) in enumerate(zip(self._workers, self._ready_events)):
            if not ready.wait(timeout=timeout):
                raise TimeoutError(f"Worker {i} failed to initialize within {timeout}s")

    def stop(self, timeout: float = 30.0):
        """
        Gracefully stop all workers.

        Sends N sentinel values (None) to the input queue, then
        waits for all workers to join.
        """
        for _ in self._workers:
            self._input_queue.put(None)  # Sentinel

        for w in self._workers:
            w.join(timeout=timeout)
            if w.is_alive():
                w.terminate()

        self._workers.clear()
        self._ready_events.clear()

    def health_check(self) -> Dict[str, Any]:
        """
        Check if all workers are alive.

        Returns dict with alive/dead counts and dead worker IDs.
        Used by the Result Receiver to detect zombie situations.
        """
        alive = sum(1 for w in self._workers if w.is_alive())
        dead = [i for i, w in enumerate(self._workers) if not w.is_alive()]
        return {
            "total": len(self._workers),
            "alive": alive,
            "dead_workers": dead,
        }
```

**Key design points:**

- Workers are **stateless with respect to KIE** — they produce markdown only
- The `kie_config` is passed through the result (from payload) so the Result Receiver has it
- The pool is **fixed size** — no dynamic scaling due to Windows `spawn` overhead
- Health checking enables the supervisor to detect crashed workers

---

### 6.3 The Result Receiver (Sink)

**Location:** `pipeline/core/result_receiver.py` (NEW FILE)

**Responsibility:** Dedicated thread in the main process that monitors the result queue, runs per-job KIE, updates job state in the store, and fires callbacks.

```python
# pipeline/core/result_receiver.py

import threading
from typing import Optional, Callable, List
from pipeline.core.queue import ResultQueue, JobResult
from pipeline.core.job_store import JobStore, JobStatus
from pipeline.stages.key_info_extractor import KeyInfoExtractor
from configs.key_info_config import KeyInfoConfig

class ResultReceiver:
    """
    Runs in a dedicated daemon thread. Continuously monitors the
    result queue and processes completed/failed results.

    For successful results where KIE is requested:
    1. Reads the markdown output from disk
    2. Creates a KeyInfoExtractor with the job's specific KIE config
    3. Runs extraction
    4. Saves key_info.json to the job's output directory
    5. Updates job status to COMPLETED (with KIE results)

    For failed results:
    1. Updates job status to FAILED with error details

    Also:
    - Fires webhook callbacks on completion/failure
    - Notifies registered listeners (for WebSocket push, future)
    """

    def __init__(
        self,
        result_queue: ResultQueue,
        job_store: JobStore,
        global_kie_config: KeyInfoConfig,   # Fallback for LLM connection settings
        on_status_change: Optional[Callable] = None,
    ):
        self._queue = result_queue
        self._store = job_store
        self._global_kie_config = global_kie_config
        self._on_status_change = on_status_change
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    def start(self):
        """Start the receiver thread."""
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self):
        """Signal the receiver to stop and wait for it."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=10.0)

    def _run_loop(self):
        """Main loop — blocks on result_queue.get()."""
        while not self._stop_event.is_set():
            try:
                result: JobResult = self._queue.get(timeout=1.0)
            except Exception:  # queue.Empty on timeout
                continue

            self._handle_result(result)

    def _handle_result(self, result: JobResult):
        """Process a single result from a worker."""

        if result.status == "failed":
            self._store.update_status(
                result.job_id,
                JobStatus.FAILED,
                error=result.error,
            )
            self._fire_webhook(result.job_id)
            self._notify(result.job_id, JobStatus.FAILED)
            return

        # Worker succeeded — markdown is on disk
        # Now run KIE if config is provided
        if result.kie_config and result.markdown_path:
            self._store.update_status(result.job_id, JobStatus.KIE_RUNNING)
            self._notify(result.job_id, JobStatus.KIE_RUNNING)

            try:
                self._run_kie(result)
                self._store.update_status(result.job_id, JobStatus.COMPLETED)
            except Exception as e:
                # KIE failed but document processing succeeded
                self._store.update_status(
                    result.job_id,
                    JobStatus.COMPLETED_PARTIAL,
                    error=f"KIE failed: {e}",
                )
        else:
            self._store.update_status(result.job_id, JobStatus.COMPLETED)

        self._fire_webhook(result.job_id)
        self._notify(result.job_id, JobStatus.COMPLETED)

    def _run_kie(self, result: JobResult):
        """
        Run Key Information Extraction with PER-JOB config.

        The job's kie_config dict overrides only the extraction-definition
        fields of the global KIE config. LLM connection settings
        (provider, base_url, model) come from the global config.
        """
        # Start from global config (has LLM connection details)
        merged_config = self._merge_kie_config(
            base=self._global_kie_config,
            overrides=result.kie_config,
        )

        # Create a fresh extractor with this job's config
        extractor = KeyInfoExtractor(config=merged_config)

        # Read markdown from disk
        from pathlib import Path
        markdown_path = Path(result.markdown_path)
        markdown_content = markdown_path.read_text(encoding="utf-8")

        # Run extraction
        key_info = extractor.process(markdown_content)

        # Save to job's output directory
        import json
        output_path = Path(result.output_dir) / "key_info.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(key_info, f, indent=2, ensure_ascii=False)

    def _merge_kie_config(
        self,
        base: KeyInfoConfig,
        overrides: dict,
    ) -> KeyInfoConfig:
        """
        Merge per-job KIE overrides onto the global KIE config.

        Per-job overrides can set:
          - system_prompt
          - extraction_keys
          - regex_patterns
          - regex_descriptions
          - validation_rules
          - force_prompt

        Global config provides (NOT overridable per-job):
          - llm_provider, llm_base_url, llm_api_key, key_info_llm_model
          - temperature, max_tokens, top_p, timeout
          - thinking_mode
          - max_retries, retry_with_simpler_prompt, fallback_to_regex_only
          - validate_json_output, clean_json_output, fill_missing_with_null
        """
        config_dict = base.to_dict()

        # Only allow extraction-definition overrides
        ALLOWED_OVERRIDES = {
            "system_prompt",
            "extraction_keys",
            "regex_patterns",
            "regex_descriptions",
            "validation_rules",
            "force_prompt",
        }

        for key, value in overrides.items():
            if key in ALLOWED_OVERRIDES:
                config_dict[key] = value

        return KeyInfoConfig.from_dict(config_dict)

    def _fire_webhook(self, job_id: str):
        """Fire webhook if the job has a webhook_url configured."""
        job = self._store.get_job(job_id)
        if not job or not job.webhook_url:
            return

        import httpx
        try:
            httpx.post(
                job.webhook_url,
                json={
                    "job_id": job_id,
                    "status": job.status.value,
                    "output_dir": job.output_dir,
                    "error": job.error,
                },
                timeout=10.0,
            )
        except Exception:
            pass  # Webhook failure is non-fatal

    def _notify(self, job_id: str, status: JobStatus):
        """Notify registered listeners (for WebSocket push, future)."""
        if self._on_status_change:
            self._on_status_change(job_id, status)
```

**Key design points:**

- KIE runs in the **main process**, not in workers — this is where per-job config is applied
- The `_merge_kie_config` method enforces a strict boundary: per-job overrides only affect extraction definitions, not LLM infrastructure settings
- `KeyInfoExtractor` is lightweight (no heavy model loading) — it just builds prompts and makes HTTP calls to the LLM server. Creating a fresh instance per job is cheap.
- KIE failure does not fail the entire job — it produces `COMPLETED_PARTIAL` status
- Webhook firing is fire-and-forget (non-fatal)

---

### 6.4 The Job Store (SQLite)

**Location:** `pipeline/core/job_store.py` (NEW FILE, replaces `job_manager.py`)

**Responsibility:** Persistent, crash-safe job state storage using SQLite with WAL mode.

```python
# pipeline/core/job_store.py

import sqlite3
import uuid
import json
from enum import Enum
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Dict, Any, List
from dataclasses import dataclass

class JobStatus(str, Enum):
    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    KIE_RUNNING = "KIE_RUNNING"
    COMPLETED = "COMPLETED"
    COMPLETED_PARTIAL = "COMPLETED_PARTIAL"   # Processing OK, KIE failed
    FAILED = "FAILED"
    INTERRUPTED = "INTERRUPTED"               # Server restart while PROCESSING
    TIMED_OUT = "TIMED_OUT"                   # Stale PROCESSING > threshold

@dataclass
class Job:
    id: str
    input_path: str
    output_dir: str
    status: JobStatus
    source: str                               # "api" | "cli" | "tui"
    created_at: str                           # ISO 8601
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    duration_seconds: Optional[float] = None
    error: Optional[str] = None
    kie_config: Optional[Dict[str, Any]] = None
    webhook_url: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    result_summary: Optional[Dict[str, Any]] = None

class JobStore:
    """
    SQLite-backed job persistence with WAL mode.

    Thread-safe for concurrent reads. Uses short transactions
    for writes. Single writer model (only main process writes).

    Schema:
        jobs (
            id TEXT PRIMARY KEY,
            input_path TEXT NOT NULL,
            output_dir TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'PENDING',
            source TEXT NOT NULL DEFAULT 'api',
            created_at TEXT NOT NULL,
            started_at TEXT,
            completed_at TEXT,
            duration_seconds REAL,
            error TEXT,
            kie_config TEXT,        -- JSON serialized
            webhook_url TEXT,
            metadata TEXT,          -- JSON serialized
            result_summary TEXT     -- JSON serialized
        )

    Indexes:
        idx_jobs_status ON jobs(status)
        idx_jobs_created_at ON jobs(created_at)
    """

    def __init__(self, db_path: str = "output/pipeline_jobs.db"):
        self._db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        """Get a connection with WAL mode and short timeout."""
        conn = sqlite3.connect(self._db_path, timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        """Create tables and indexes if they don't exist."""
        with self._get_conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    input_path TEXT NOT NULL,
                    output_dir TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    source TEXT NOT NULL DEFAULT 'api',
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    completed_at TEXT,
                    duration_seconds REAL,
                    error TEXT,
                    kie_config TEXT,
                    webhook_url TEXT,
                    metadata TEXT,
                    result_summary TEXT
                )
            """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_created_at ON jobs(created_at)"
            )

            # On startup: mark stale PROCESSING/KIE_RUNNING jobs as INTERRUPTED
            conn.execute("""
                UPDATE jobs
                SET status = 'INTERRUPTED'
                WHERE status IN ('PROCESSING', 'KIE_RUNNING')
            """)

    def create_job(
        self,
        input_path: str,
        output_dir: str,
        source: str = "api",
        kie_config: Optional[Dict] = None,
        webhook_url: Optional[str] = None,
        metadata: Optional[Dict] = None,
    ) -> str:
        """Create a new job record with PENDING status. Returns job_id."""
        job_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()

        with self._get_conn() as conn:
            conn.execute(
                """INSERT INTO jobs
                   (id, input_path, output_dir, status, source, created_at,
                    kie_config, webhook_url, metadata)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    job_id, input_path, output_dir,
                    JobStatus.PENDING.value, source, now,
                    json.dumps(kie_config) if kie_config else None,
                    webhook_url,
                    json.dumps(metadata) if metadata else None,
                ),
            )
        return job_id

    def update_status(
        self,
        job_id: str,
        status: JobStatus,
        error: Optional[str] = None,
        result_summary: Optional[Dict] = None,
    ):
        """
        Update job status with automatic timestamp management.

        PENDING → PROCESSING:  sets started_at
        PROCESSING → *:        sets completed_at + duration_seconds
        KIE_RUNNING → *:       sets completed_at + duration_seconds
        """
        now = datetime.now(timezone.utc).isoformat()

        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT started_at, created_at FROM jobs WHERE id = ?",
                (job_id,),
            ).fetchone()

            if not row:
                return

            updates = {"status": status.value}

            if status == JobStatus.PROCESSING and not row["started_at"]:
                updates["started_at"] = now

            if status in (
                JobStatus.COMPLETED, JobStatus.COMPLETED_PARTIAL,
                JobStatus.FAILED, JobStatus.TIMED_OUT,
            ):
                updates["completed_at"] = now
                if row["started_at"]:
                    started = datetime.fromisoformat(row["started_at"])
                    completed = datetime.fromisoformat(now)
                    updates["duration_seconds"] = (completed - started).total_seconds()

            if error:
                updates["error"] = error

            if result_summary:
                updates["result_summary"] = json.dumps(result_summary)

            set_clause = ", ".join(f"{k} = ?" for k in updates)
            values = list(updates.values()) + [job_id]
            conn.execute(f"UPDATE jobs SET {set_clause} WHERE id = ?", values)

    def get_job(self, job_id: str) -> Optional[Job]:
        """Get a single job by ID."""
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
            return self._row_to_job(row) if row else None

    def get_queue_position(self, job_id: str) -> Optional[int]:
        """
        Get 1-based queue position for a PENDING job.
        Returns None if job is not PENDING.
        """
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT id FROM jobs WHERE status = 'PENDING' ORDER BY created_at",
            ).fetchall()
            for i, row in enumerate(rows):
                if row["id"] == job_id:
                    return i + 1
        return None

    def queue_stats(self) -> Dict[str, Any]:
        """
        Get global queue statistics for UI display.

        Returns:
            {
                "pending_count": 5,
                "processing_count": 2,
                "completed_count": 100,
                "failed_count": 3,
                "avg_processing_time": 12.5,  # seconds
            }
        """
        with self._get_conn() as conn:
            counts = {}
            for status in JobStatus:
                row = conn.execute(
                    "SELECT COUNT(*) as cnt FROM jobs WHERE status = ?",
                    (status.value,),
                ).fetchone()
                counts[f"{status.value.lower()}_count"] = row["cnt"]

            avg_row = conn.execute(
                "SELECT AVG(duration_seconds) as avg_dur FROM jobs "
                "WHERE status = 'COMPLETED' AND duration_seconds IS NOT NULL"
            ).fetchone()
            counts["avg_processing_time"] = avg_row["avg_dur"]

        return counts

    def list_jobs(
        self,
        status: Optional[JobStatus] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[Job]:
        """List jobs with optional status filter, ordered by created_at DESC."""
        with self._get_conn() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM jobs WHERE status = ? ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (status.value, limit, offset),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
        return [self._row_to_job(r) for r in rows]

    def detect_stale_jobs(self, max_age_seconds: float = 3600.0) -> List[str]:
        """
        Find jobs stuck in PROCESSING longer than max_age_seconds.
        Returns list of stale job IDs (caller should mark TIMED_OUT).
        """
        with self._get_conn() as conn:
            rows = conn.execute(
                """SELECT id FROM jobs
                   WHERE status IN ('PROCESSING', 'KIE_RUNNING')
                   AND started_at IS NOT NULL
                   AND (julianday('now') - julianday(started_at)) * 86400 > ?""",
                (max_age_seconds,),
            ).fetchall()
        return [r["id"] for r in rows]

    def _row_to_job(self, row: sqlite3.Row) -> Job:
        """Convert a database row to a Job dataclass."""
        return Job(
            id=row["id"],
            input_path=row["input_path"],
            output_dir=row["output_dir"],
            status=JobStatus(row["status"]),
            source=row["source"],
            created_at=row["created_at"],
            started_at=row["started_at"],
            completed_at=row["completed_at"],
            duration_seconds=row["duration_seconds"],
            error=row["error"],
            kie_config=json.loads(row["kie_config"]) if row["kie_config"] else None,
            webhook_url=row["webhook_url"],
            metadata=json.loads(row["metadata"]) if row["metadata"] else None,
            result_summary=json.loads(row["result_summary"]) if row["result_summary"] else None,
        )
```

**Key design points:**

- WAL mode enables concurrent reads without blocking
- `PRAGMA busy_timeout=5000` prevents immediate `database is locked` errors
- On startup, stale `PROCESSING` jobs are marked `INTERRUPTED` (crash recovery)
- `detect_stale_jobs` enables timeout detection for zombie workers
- JSON columns (`kie_config`, `metadata`, `result_summary`) are serialized as TEXT — good enough for single-server, avoids schema complexity

---

### 6.5 The KIE Service (Per-Job Config)

**How per-job KIE config works — the complete flow:**

```
                  ┌──────────────────────────────────────────────┐
                  │            KIE Config Layers                 │
                  │                                              │
                  │  Layer 1: LLM Infrastructure (GLOBAL)        │
                  │  ┌────────────────────────────────────────┐  │
                  │  │ llm_provider: "llamacpp"               │  │
                  │  │ llm_base_url: "http://localhost:8080/…" │  │
                  │  │ key_info_llm_model: "qwen3:0.6b"       │  │
                  │  │ temperature: 0.0                        │  │
                  │  │ max_tokens: 1500                        │  │
                  │  │ timeout: 120.0                          │  │
                  │  │ max_retries: 2                          │  │
                  │  └────────────────────────────────────────┘  │
                  │     ↑ Set at server startup, never changes   │
                  │                                              │
                  │  Layer 2: Extraction Definition (PER-JOB)    │
                  │  ┌────────────────────────────────────────┐  │
                  │  │ system_prompt: "Extract invoice..."     │  │
                  │  │ extraction_keys: ["inv_no", "total"]    │  │
                  │  │ validation_rules: {"inv_no": "..."}     │  │
                  │  │ regex_patterns: {"inv_no": "INV-\\d+"}  │  │
                  │  │ regex_descriptions: {"inv_no": "..."}   │  │
                  │  │ force_prompt: null                       │  │
                  │  └────────────────────────────────────────┘  │
                  │     ↑ Sent per-job in POST /jobs body        │
                  │       Can use a saved template or custom     │
                  │                                              │
                  └──────────────────────────────────────────────┘

Flow:
  Client sends POST /jobs with kie_config = {extraction definition}
    → Dispatcher stores kie_config in job record + queue payload
    → Worker processes document → produces markdown (no KIE)
    → Worker puts result + kie_config on result queue
    → Result Receiver picks up result
    → Result Receiver merges: global LLM infra + per-job extraction def
    → Result Receiver creates KeyInfoExtractor(merged_config)
    → Result Receiver calls extractor.process(markdown)
    → Result Receiver saves key_info.json
    → Job status → COMPLETED
```

---

## 7. Per-Job KIE Configuration — Deep Dive

### 7.1 What's Overridable Per-Job vs Global

| Field                | Scope       | Rationale                                                        |
| -------------------- | ----------- | ---------------------------------------------------------------- |
| `system_prompt`      | **Per-Job** | Different extraction tasks need different instructions           |
| `extraction_keys`    | **Per-Job** | User A extracts invoice fields, User B extracts contract parties |
| `validation_rules`   | **Per-Job** | Validation depends on the extraction target                      |
| `regex_patterns`     | **Per-Job** | Different document types need different regex pre-extraction     |
| `regex_descriptions` | **Per-Job** | Descriptions accompany the regex patterns                        |
| `force_prompt`       | **Per-Job** | Some users have finetuned models with specific prompts           |
| `llm_provider`       | **Global**  | Infrastructure decision, not per-job                             |
| `llm_base_url`       | **Global**  | All jobs hit the same LLM server                                 |
| `key_info_llm_model` | **Global**  | Model loaded on the LLM server, can't change per-request         |
| `temperature`        | **Global**  | Consistent behavior across jobs                                  |
| `max_tokens`         | **Global**  | Resource management                                              |
| `timeout`            | **Global**  | Infrastructure setting                                           |
| `max_retries`        | **Global**  | Infrastructure setting                                           |
| `thinking_mode`      | **Global**  | Model capability, not per-job                                    |

### 7.2 KIE Templates (Reusable Configs)

Users shouldn't have to manually construct `kie_config` JSON every time. The system supports **KIE Templates** — named, reusable extraction configurations stored in a SQLite table or config files.

```
┌──────────────────────────────────────────────────────────────┐
│                    KIE Template System                        │
│                                                              │
│  Built-in Templates (from existing presets):                 │
│  ┌────────────────────────────────────────────────────────┐  │
│  │ "vehicle_document"  → prompt + keys + regex for VEHICLE docs   │  │
│  │ "order_document" → prompt + keys + regex for ORDER docs  │  │
│  │ "generic"       → "extract all info as JSON"           │  │
│  └────────────────────────────────────────────────────────┘  │
│                                                              │
│  User-Created Templates:                                     │
│  ┌────────────────────────────────────────────────────────┐  │
│  │ "my_invoices"   → custom prompt + keys for invoices    │  │
│  │ "contracts_v2"  → updated extraction for contracts     │  │
│  └────────────────────────────────────────────────────────┘  │
│                                                              │
│  Usage in API:                                               │
│  POST /jobs                                                  │
│    { "file": ..., "kie_template": "vehicle_document" }           │
│  OR                                                          │
│    { "file": ..., "kie_config": { custom inline config } }   │
│  OR                                                          │
│    { "file": ... }  ← uses "generic" default                 │
│                                                              │
│  Management API:                                             │
│  GET    /config/kie-templates           → list all           │
│  GET    /config/kie-templates/{name}    → get one            │
│  POST   /config/kie-templates           → create/update      │
│  DELETE /config/kie-templates/{name}    → delete             │
│                                                              │
└──────────────────────────────────────────────────────────────┘
```

**Storage:** KIE templates are stored in a `kie_templates` table in the same SQLite database:

```sql
CREATE TABLE IF NOT EXISTS kie_templates (
    name TEXT PRIMARY KEY,
    description TEXT,
    system_prompt TEXT,
    extraction_keys TEXT,       -- JSON array
    validation_rules TEXT,      -- JSON object
    regex_patterns TEXT,        -- JSON object
    regex_descriptions TEXT,    -- JSON object
    force_prompt TEXT,          -- JSON object or NULL
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
```

### 7.3 Populating Initial Templates from Existing Presets

The current presets (e.g., `vehicle_document.py`, `order_document.py`) contain `KeyInfoConfig` objects with preset-specific prompts and keys. During migration, these should be extracted and stored as KIE templates in the database. The pipeline's static config (OCR, layout, table settings) and the KIE extraction config become **separate concerns**:

- Pipeline preset (e.g., `high_quality`) → controls OCR/layout/table settings → applied at worker startup
- KIE template (e.g., `vehicle_document_kie`) → controls extraction prompt/keys/regex → applied per-job

### 7.4 How Clients Specify KIE Config

| Client     | Method                                                                   | Example                                                               |
| ---------- | ------------------------------------------------------------------------ | --------------------------------------------------------------------- |
| **Web UI** | Dropdown to select KIE template + optional override fields               | Select "vehicle_document" template, optionally edit prompt in a text area |
| **CLI**    | `--kie-template vehicle_document` flag OR `--kie-config path/to/config.json` | `pipeline-cli submit invoice.pdf --kie-template my_invoices`          |
| **TUI**    | KIE template selector in sidebar + inline editing                        | Select template from list, view/edit extraction keys                  |
| **API**    | JSON body with `kie_template` name OR inline `kie_config` object         | `POST /jobs {"file": ..., "kie_template": "generic"}`                 |

### 7.5 The LLM Server — A Separate Concern

Currently, the LLM communication is embedded in `KeyInfoExtractor.process()` as HTTP calls to `localhost:8080`. This is already the right architecture — the LLM server (llama.cpp, Ollama, etc.) runs as an independent service. The only thing that changes per-job is the **prompt content** sent in the HTTP request body. This means:

- No model reloading per-job
- No worker re-initialization
- The LLM server handles its own concurrency
- The `KeyInfoExtractor` is just an HTTP client that builds prompts and parses responses

---

## 8. Data Flow — End to End

### 8.1 Happy Path (Single Document)

```
Step  Component           Action                           State
──────────────────────────────────────────────────────────────────────
  1   Client              POST /jobs with file upload       —
                          + optional kie_config

  2   FastAPI             Save uploaded file to disk         —
                          e.g., /output/jobs/{job_id}/input.pdf

  3   Dispatcher          Validate input exists              —
                          Create job in SQLite               PENDING
                          Push JobPayload to InputQueue      —

  4   FastAPI             Return { job_id, status: PENDING } —
                          Client starts polling GET /jobs/{id}

  5   Worker (any)        Pull JobPayload from InputQueue    —
                          (Worker has no idea about KIE config)

  6   JobStore            Update status                      PROCESSING
                          (Worker or Dispatcher triggers this
                           right before/after dequeue)

  7   Worker              pipeline.process(input_path):
                            → InputLoader: load PDF pages
                            → ImageProcessor: orientation fix
                            → LayoutExecutor: detect regions
                            → OCRExecutor: extract text
                            → TableExecutor: recognize tables
                            → MarkdownGenerator: build markdown
                          Save markdown to output_dir         —

  8   Worker              Push JobResult to ResultQueue:
                          { job_id, status: "success",
                            markdown_path, kie_config }       —

  9   ResultReceiver      Pull JobResult from ResultQueue     —
                          Update status                       KIE_RUNNING

 10   ResultReceiver      Merge: global KIE config +
                          per-job kie_config overrides
                          Create KeyInfoExtractor(merged)
                          Read markdown from disk
                          Run extractor.process(markdown):
                            → regex_extract (per-job patterns)
                            → build_prompt (per-job prompt/keys)
                            → HTTP POST to LLM server
                            → parse JSON response
                            → post-process
                          Save key_info.json to output_dir    —

 11   ResultReceiver      Update status                       COMPLETED
                          Fire webhook (if configured)
                          Notify listeners (WebSocket future)

 12   Client              GET /jobs/{id} → COMPLETED
                          GET /jobs/{id}/results → download
```

### 8.2 Data Flow Diagram

```
                                    DATA PLANE (Disk)
                                    ──────────────────
                                   /output/jobs/{job_id}/
                                     ├── input.pdf    ← saved by API on upload
                                     ├── page_1.png   ← written by Worker
                                     ├── page_2.png
                                     ├── output.md    ← written by Worker
                                     └── key_info.json ← written by ResultReceiver

CONTROL PLANE                      EXECUTION PLANE
──────────────                     ───────────────

Client ──POST──▶ FastAPI
                   │
                   ▼
              Dispatcher
                   │ create_job()
                   ▼
              ┌─────────┐
              │ SQLite   │
              │ (PENDING)│
              └─────────┘
                   │ put()
                   ▼
            ┌──────────┐
            │InputQueue│──────────▶ Worker
            └──────────┘              │
                                      │ process()
                                      │ read from disk, write to disk
                                      │
                                      ▼
                               ┌──────────┐
                     Worker ──▶│ResultQueue│
                               └──────┬───┘
                                      │
                                      ▼
                              ResultReceiver
                                 │ run_kie()
                                 │ read markdown from disk
                                 │ HTTP POST to LLM server
                                 │ write key_info.json to disk
                                 │ update_status()
                                 ▼
                            ┌─────────┐
                            │ SQLite   │
                            │(COMPLET.)│
                            └─────────┘
                                 │
Client ──GET──▶ FastAPI ─────────┘
```

### 8.3 Error Path

```
Worker crashes during processing:
  → WorkerPool.health_check() detects dead worker
  → PipelineManager restarts the worker
  → Stale job detected via detect_stale_jobs() → marked TIMED_OUT
  → Client sees status: TIMED_OUT on next poll

KIE fails (LLM timeout, bad JSON, etc.):
  → ResultReceiver catches exception
  → Job marked COMPLETED_PARTIAL (document processed, KIE failed)
  → Client gets the markdown output but no key_info.json
  → Error details in job.error field

File not found / corrupt PDF:
  → Worker catches exception
  → Puts failed JobResult on ResultQueue
  → ResultReceiver marks job FAILED with error message
```

---

## 9. Communication Model

### 9.1 The Golden Rule

> **Everything talks to ONE authoritative backend API.**
> No custom IPC between CLI/TUI/FastAPI/workers.
> Use message queues + a shared state store.

### 9.2 How Each Component Communicates

| From           | To             | Method                                  | What's Sent                                        |
| -------------- | -------------- | --------------------------------------- | -------------------------------------------------- |
| CLI/TUI/WebUI  | FastAPI        | **HTTP**                                | Job submissions, status queries, config management |
| FastAPI        | Dispatcher     | **Direct function call** (same process) | `submit(path, kie_config, ...)`                    |
| Dispatcher     | JobStore       | **SQLite** (same process)               | `create_job()` inserts PENDING record              |
| Dispatcher     | InputQueue     | **`mp.Queue.put()`**                    | `JobPayload(job_id, path, kie_config)`             |
| InputQueue     | Worker         | **`mp.Queue.get()`**                    | Worker pulls `JobPayload`                          |
| Worker         | ResultQueue    | **`mp.Queue.put()`**                    | `JobResult(job_id, status, paths, kie_config)`     |
| ResultQueue    | ResultReceiver | **`mp.Queue.get()`**                    | Receiver pulls `JobResult`                         |
| ResultReceiver | JobStore       | **SQLite** (same process)               | `update_status()`                                  |
| ResultReceiver | LLM Server     | **HTTP**                                | KIE prompt → LLM response                          |
| ResultReceiver | Webhook URL    | **HTTP**                                | Completion notification                            |
| FastAPI        | JobStore       | **SQLite** (same process)               | `get_job()`, `list_jobs()`, `queue_stats()`        |

### 9.3 What's NOT Used

| ❌ Anti-Pattern                                                 | ✅ Replacement                                      |
| --------------------------------------------------------------- | --------------------------------------------------- |
| Subprocess stdin/stdout parsing (TUI↔CLI)                       | TUI calls HTTP API                                  |
| Shared `jobs.json` file polling (TUI JobTable)                  | TUI polls `GET /jobs` via HTTP                      |
| Environment variable `PIPELINE_JOB_HISTORY` for temp file paths | SQLite database at fixed path                       |
| `BatchKIEManager` with shared `KeyInfoExtractor` instance       | `ResultReceiver` creates per-job `KeyInfoExtractor` |
| Module-level globals for `process_manager` and `job_manager`    | `PipelineManager` instance owns all components      |

---

## 10. Job Lifecycle & State Machine

### 10.1 State Diagram

```
                              submit()
                                 │
                                 ▼
                            ┌─────────┐
                            │ PENDING  │
                            └────┬────┘
                                 │ worker dequeues
                                 ▼
                            ┌──────────────┐
                            │  PROCESSING  │
                            └───┬──────┬───┘
                                │      │
                     success    │      │   exception
                                │      │
                                ▼      ▼
                    ┌───────────┐    ┌────────┐
                    │KIE_RUNNING│    │ FAILED │
                    └──┬─────┬──┘    └────────┘
                       │     │
            KIE OK     │     │  KIE fails
                       │     │
                       ▼     ▼
              ┌───────────┐ ┌──────────────────┐
              │ COMPLETED │ │ COMPLETED_PARTIAL │
              └───────────┘ └──────────────────┘

              Timeout detection:
              PROCESSING ──(stale > 1hr)──▶ TIMED_OUT

              Server restart:
              PROCESSING ──(on startup)──▶ INTERRUPTED
              KIE_RUNNING ──(on startup)──▶ INTERRUPTED
```

### 10.2 Status Descriptions

| Status              | Meaning                                        | Client Action                     |
| ------------------- | ---------------------------------------------- | --------------------------------- |
| `PENDING`           | Queued, waiting for a worker                   | Show queue position + ETA         |
| `PROCESSING`        | Worker is running OCR/layout/table/markdown    | Show progress (future)            |
| `KIE_RUNNING`       | Document processed, LLM extraction in progress | Show "Extracting info..."         |
| `COMPLETED`         | Everything succeeded                           | Download results                  |
| `COMPLETED_PARTIAL` | Document processed, KIE failed                 | Download markdown, show KIE error |
| `FAILED`            | Document processing failed                     | Show error, allow retry           |
| `TIMED_OUT`         | Stuck in PROCESSING too long                   | Show error, allow retry           |
| `INTERRUPTED`       | Server restarted while processing              | Show warning, allow resubmit      |

---

## 11. Queue Design

### 11.1 Queue Types

Two queues, both using `multiprocessing.Queue`:

```python
# pipeline/core/queue.py (NEW FILE)

import multiprocessing as mp
from dataclasses import dataclass
from typing import Optional, Dict, Any

@dataclass
class JobPayload:
    """Lightweight reference pushed to InputQueue. No file data."""
    job_id: str
    input_path: str          # Absolute path — worker reads from disk
    output_dir: str          # Absolute path — worker writes to disk
    kie_config: Optional[Dict[str, Any]] = None  # Per-job KIE extraction config

@dataclass
class JobResult:
    """Result pushed to ResultQueue by workers."""
    job_id: str
    status: str              # "success" | "failed"
    output_dir: str          # Where output files were written
    markdown_path: Optional[str] = None   # Path to generated markdown
    kie_config: Optional[Dict[str, Any]] = None  # Passed through for ResultReceiver
    error: Optional[str] = None

class QueueFullError(Exception):
    """Raised when the input queue is at capacity."""
    pass

class InputQueue:
    """Bounded queue for job distribution to workers."""

    def __init__(self, maxsize: int = 100):
        self._queue = mp.Queue(maxsize=maxsize)
        self._maxsize = maxsize

    def put(self, payload: Optional[JobPayload], timeout: float = 1.0):
        """
        Enqueue a job payload. Raises QueueFullError if full.
        None payload is used as a shutdown sentinel.
        """
        try:
            self._queue.put(payload, timeout=timeout)
        except Exception:  # queue.Full
            raise QueueFullError(
                f"Input queue is full (max {self._maxsize}). "
                "Server is overloaded — try again later."
            )

    def get(self, timeout: Optional[float] = None):
        """Block until a payload is available."""
        if timeout:
            return self._queue.get(timeout=timeout)
        return self._queue.get()

    def qsize(self) -> int:
        """Approximate queue size (not reliable for synchronization)."""
        return self._queue.qsize()

class ResultQueue:
    """Unbounded queue for results from workers."""

    def __init__(self):
        self._queue = mp.Queue()

    def put(self, result: JobResult):
        self._queue.put(result)

    def get(self, timeout: Optional[float] = None):
        if timeout:
            return self._queue.get(timeout=timeout)
        return self._queue.get()
```

### 11.2 Queue Sizing & Backpressure

| Queue       | Bounded? | Default Size | Overflow Behavior                                        |
| ----------- | -------- | ------------ | -------------------------------------------------------- |
| InputQueue  | **Yes**  | 100          | `QueueFullError` → API returns `503 Service Unavailable` |
| ResultQueue | No       | Unbounded    | Workers always succeed in posting results                |

**Why bound the input queue?** If the API accepts 10,000 documents instantly, unbounded queue consumes memory. The bounded queue acts as backpressure — the API tells clients to slow down.

### 11.3 What Goes Through Queues (and What Doesn't)

```
✅ Through InputQueue:  job_id, input_path, output_dir, kie_config (small dict)
✅ Through ResultQueue: job_id, status, output_dir, markdown_path, kie_config, error

❌ NEVER through queues: PDF bytes, image arrays, large JSON blobs, model weights
   → Workers read/write files on disk. Queues carry references only.
```

---

## 12. API Design (FastAPI)

### 12.1 Endpoint Specification

```python
# pipeline/api/main.py (REWRITTEN)

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from contextlib import asynccontextmanager
from typing import Optional
import json

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup:
      1. Initialize JobStore (SQLite)
      2. Load pipeline config (preset from env/args)
      3. Create PipelineManager (Dispatcher + WorkerPool + ResultReceiver)
      4. Start workers + result receiver

    Shutdown:
      1. Stop accepting new jobs
      2. Drain worker pool gracefully
      3. Stop result receiver
    """
    global pipeline_manager

    pipeline_manager = PipelineManager(
        pipeline_preset=os.getenv("PIPELINE_PRESET", "high_quality"),
        num_workers=int(os.getenv("NUM_WORKERS", "1")),
        db_path="output/pipeline_jobs.db",
        queue_maxsize=100,
    )
    pipeline_manager.start()

    yield

    pipeline_manager.stop()


app = FastAPI(title="Document Processing Pipeline", lifespan=lifespan)

# ─── Job Endpoints ──────────────────────────────────────────────────

@app.post("/jobs")
async def submit_job(
    file: UploadFile = File(None),
    input_path: Optional[str] = Form(None),
    kie_template: Optional[str] = Form(None),
    kie_config: Optional[str] = Form(None),   # JSON string
    webhook_url: Optional[str] = Form(None),
    metadata: Optional[str] = Form(None),      # JSON string
):
    """
    Submit a document for processing.

    File source (one required):
      - file: Upload a file directly
      - input_path: Path to a file already on the server's filesystem

    KIE config (optional, pick one):
      - kie_template: Name of a saved KIE template (e.g., "vehicle_document")
      - kie_config: Inline JSON with extraction config overrides
      - Neither: Uses "generic" default ("extract all info as JSON")

    Returns: { job_id, status: "PENDING", queue_position, estimated_wait }
    """
    # Resolve KIE config
    resolved_kie = _resolve_kie_config(kie_template, kie_config)

    # Save uploaded file or validate input_path
    actual_path = _resolve_input(file, input_path, job_id)

    # Submit via dispatcher
    try:
        job_id = pipeline_manager.dispatcher.submit(
            input_path=actual_path,
            output_dir=_make_output_dir(job_id),
            kie_config=resolved_kie,
            webhook_url=webhook_url,
            metadata=json.loads(metadata) if metadata else None,
        )
    except QueueFullError:
        raise HTTPException(503, "Server overloaded. Try again later.")

    # Return with queue info
    position = pipeline_manager.job_store.get_queue_position(job_id)
    stats = pipeline_manager.job_store.queue_stats()

    return {
        "job_id": job_id,
        "status": "PENDING",
        "queue_position": position,
        "estimated_wait_seconds": _estimate_wait(position, stats),
    }

@app.get("/jobs/{job_id}")
async def get_job_status(job_id: str):
    """
    Get full job status with queue position (if pending).

    Returns:
      {
        "job_id": "...",
        "status": "PROCESSING",
        "input_path": "...",
        "output_dir": "...",
        "created_at": "...",
        "started_at": "...",
        "completed_at": null,
        "duration_seconds": null,
        "error": null,
        "queue_position": null,     // Only for PENDING jobs
        "estimated_wait": null,     // Only for PENDING jobs
        "result_summary": null,     // Only for COMPLETED jobs
      }
    """
    job = pipeline_manager.job_store.get_job(job_id)
    if not job:
        raise HTTPException(404, f"Job {job_id} not found")

    response = _job_to_response(job)

    if job.status == JobStatus.PENDING:
        response["queue_position"] = pipeline_manager.job_store.get_queue_position(job_id)
        stats = pipeline_manager.job_store.queue_stats()
        response["estimated_wait_seconds"] = _estimate_wait(
            response["queue_position"], stats
        )

    return response

@app.get("/jobs")
async def list_jobs(
    status: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
):
    """List jobs with optional status filter."""
    status_enum = JobStatus(status) if status else None
    jobs = pipeline_manager.job_store.list_jobs(
        status=status_enum, limit=limit, offset=offset
    )
    return [_job_to_response(j) for j in jobs]

@app.get("/jobs/{job_id}/results")
async def get_job_results(job_id: str):
    """
    Get the results for a completed job.

    Returns: { markdown, key_info, output_files }
    """
    job = pipeline_manager.job_store.get_job(job_id)
    if not job:
        raise HTTPException(404)
    if job.status not in (JobStatus.COMPLETED, JobStatus.COMPLETED_PARTIAL):
        raise HTTPException(400, f"Job is {job.status.value}, not completed")

    return _collect_results(job)

@app.get("/jobs/{job_id}/download/{filename}")
async def download_file(job_id: str, filename: str):
    """Download a specific output file from a completed job."""
    job = pipeline_manager.job_store.get_job(job_id)
    if not job:
        raise HTTPException(404)

    file_path = Path(job.output_dir) / filename
    if not file_path.exists():
        raise HTTPException(404, f"File {filename} not found")

    return FileResponse(file_path)

# ─── Queue Endpoints ────────────────────────────────────────────────

@app.get("/queue/stats")
async def get_queue_stats():
    """
    Get global queue statistics.

    Returns:
      {
        "pending_count": 5,
        "processing_count": 2,
        "completed_count": 100,
        "failed_count": 3,
        "avg_processing_time": 12.5,
        "queue_capacity": 100,
        "queue_utilization": 0.05,
      }
    """
    stats = pipeline_manager.job_store.queue_stats()
    stats["queue_capacity"] = pipeline_manager.queue_maxsize
    stats["queue_utilization"] = (
        pipeline_manager.dispatcher.queue_size / pipeline_manager.queue_maxsize
    )
    return stats

# ─── Config & KIE Template Endpoints ────────────────────────────────

@app.get("/config/presets")
async def list_presets():
    """List available pipeline presets (for worker config, not KIE)."""
    return list(ConfigLoader.PRESET_MAP.keys())

@app.get("/config/kie-templates")
async def list_kie_templates():
    """List all saved KIE extraction templates."""
    return pipeline_manager.job_store.list_kie_templates()

@app.get("/config/kie-templates/{name}")
async def get_kie_template(name: str):
    """Get a specific KIE template by name."""
    template = pipeline_manager.job_store.get_kie_template(name)
    if not template:
        raise HTTPException(404, f"KIE template '{name}' not found")
    return template

@app.post("/config/kie-templates")
async def create_kie_template(
    name: str = Form(...),
    description: str = Form(""),
    system_prompt: str = Form(None),
    extraction_keys: str = Form("[]"),        # JSON array
    validation_rules: str = Form("{}"),       # JSON object
    regex_patterns: str = Form("{}"),         # JSON object
    regex_descriptions: str = Form("{}"),     # JSON object
):
    """
    Create or update a KIE extraction template.

    Templates define what information to extract from documents.
    They don't control LLM infrastructure (model, URL, etc.).
    """
    pipeline_manager.job_store.save_kie_template(
        name=name,
        description=description,
        system_prompt=system_prompt,
        extraction_keys=json.loads(extraction_keys),
        validation_rules=json.loads(validation_rules),
        regex_patterns=json.loads(regex_patterns),
        regex_descriptions=json.loads(regex_descriptions),
    )
    return {"status": "saved", "name": name}

@app.delete("/config/kie-templates/{name}")
async def delete_kie_template(name: str):
    """Delete a KIE template."""
    pipeline_manager.job_store.delete_kie_template(name)
    return {"status": "deleted", "name": name}

# ─── Health & System ────────────────────────────────────────────────

@app.get("/health")
async def health_check():
    """System health including worker status."""
    worker_health = pipeline_manager.worker_pool.health_check()
    return {
        "status": "healthy" if worker_health["alive"] > 0 else "degraded",
        "workers": worker_health,
        "queue_stats": pipeline_manager.job_store.queue_stats(),
    }
```

### 12.2 Request/Response Examples

**Submit a job with a KIE template:**

```http
POST /jobs
Content-Type: multipart/form-data

file=@invoice.pdf
kie_template=vehicle_document
```

```json
// Response
{
  "job_id": "a1b2c3d4-...",
  "status": "PENDING",
  "queue_position": 3,
  "estimated_wait_seconds": 36.0
}
```

**Submit with custom inline KIE config:**

```http
POST /jobs
Content-Type: multipart/form-data

file=@contract.pdf
kie_config={"system_prompt": "Extract contract parties and dates", "extraction_keys": ["party_a", "party_b", "effective_date", "expiry_date"]}
```

**Submit with no KIE config (uses generic default):**

```http
POST /jobs
Content-Type: multipart/form-data

file=@document.pdf
```

```json
// KIE will use: {"system_prompt": "...extract all info...", "extraction_keys": []}
```

**Check job status:**

```http
GET /jobs/a1b2c3d4-...

// Response (while pending)
{
  "job_id": "a1b2c3d4-...",
  "status": "PENDING",
  "queue_position": 1,
  "estimated_wait_seconds": 12.0,
  ...
}

// Response (when done)
{
  "job_id": "a1b2c3d4-...",
  "status": "COMPLETED",
  "duration_seconds": 8.3,
  "output_dir": "output/jobs/a1b2c3d4-.../",
  ...
}
```

---

## 13. Client Integration (CLI, TUI, Web UI)

### 13.1 The Universal Rule

> All clients are **HTTP clients** to the FastAPI server.
> No client directly imports pipeline code, manages processes, or reads the SQLite database.

```
┌───────────────────────────────────────────────────────────────┐
│                     Client Architecture                       │
│                                                               │
│  ┌─────────┐   ┌──────────────┐   ┌─────────┐   ┌────────┐  │
│  │   CLI   │   │     TUI      │   │ Web UI  │   │External│  │
│  │         │   │  (Textual)   │   │(React/  │   │ System │  │
│  │ httpx   │   │  httpx +     │   │  Vue)   │   │        │  │
│  │ based   │   │  rich UI     │   │ fetch() │   │webhooks│  │
│  └────┬────┘   └──────┬───────┘   └────┬────┘   └───┬────┘  │
│       │               │                │             │        │
│       └───────────────┴────────────────┴─────────────┘        │
│                          │ HTTP                               │
│                          ▼                                    │
│               ┌────────────────────┐                          │
│               │   FastAPI Server   │                          │
│               │   localhost:8000   │                          │
│               └────────────────────┘                          │
└───────────────────────────────────────────────────────────────┘
```

### 13.2 CLI Client

**Location:** `pipeline/cli_client.py` (NEW FILE — replaces most of `main.py` and `cli.py`)

The CLI becomes a thin HTTP client:

```python
# pipeline/cli_client.py

"""
CLI client for the document processing pipeline.

All commands communicate with the FastAPI server via HTTP.
The CLI does NOT import pipeline processing code.
"""

import httpx
import click
import json
import time
import sys
from pathlib import Path

DEFAULT_API_URL = "http://localhost:8000"

@click.group()
@click.option("--api-url", default=DEFAULT_API_URL, envvar="PIPELINE_API_URL")
@click.pass_context
def cli(ctx, api_url):
    """Document Processing Pipeline CLI"""
    ctx.ensure_object(dict)
    ctx.obj["api_url"] = api_url
    ctx.obj["client"] = httpx.Client(base_url=api_url, timeout=30.0)

@cli.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option("--kie-template", default=None, help="KIE template name")
@click.option("--kie-config", default=None, help="Path to KIE config JSON file")
@click.option("--webhook-url", default=None, help="Webhook URL for completion")
@click.option("--wait/--no-wait", default=True, help="Wait for completion")
@click.pass_context
def submit(ctx, input_path, kie_template, kie_config, webhook_url, wait):
    """Submit a document for processing."""
    client = ctx.obj["client"]

    # Build form data
    files = {"file": open(input_path, "rb")}
    data = {}
    if kie_template:
        data["kie_template"] = kie_template
    if kie_config:
        data["kie_config"] = Path(kie_config).read_text()
    if webhook_url:
        data["webhook_url"] = webhook_url

    # Submit
    resp = client.post("/jobs", files=files, data=data)
    result = resp.json()
    job_id = result["job_id"]

    click.echo(f"Job submitted: {job_id}")
    click.echo(f"Queue position: {result.get('queue_position', '?')}")

    if wait:
        _poll_until_done(client, job_id)

@cli.command()
@click.argument("job_id")
@click.pass_context
def status(ctx, job_id):
    """Check job status."""
    resp = ctx.obj["client"].get(f"/jobs/{job_id}")
    _print_job(resp.json())

@cli.command()
@click.option("--status", "status_filter", default=None)
@click.option("--limit", default=20)
@click.pass_context
def jobs(ctx, status_filter, limit):
    """List recent jobs."""
    params = {"limit": limit}
    if status_filter:
        params["status"] = status_filter
    resp = ctx.obj["client"].get("/jobs", params=params)
    for job in resp.json():
        _print_job_summary(job)

@cli.command()
@click.pass_context
def queue(ctx):
    """Show queue statistics."""
    resp = ctx.obj["client"].get("/queue/stats")
    stats = resp.json()
    click.echo(f"Pending:    {stats['pending_count']}")
    click.echo(f"Processing: {stats['processing_count']}")
    click.echo(f"Completed:  {stats['completed_count']}")
    click.echo(f"Failed:     {stats['failed_count']}")
    click.echo(f"Avg time:   {stats.get('avg_processing_time', 'N/A')}s")

@cli.command()
@click.pass_context
def templates(ctx):
    """List available KIE templates."""
    resp = ctx.obj["client"].get("/config/kie-templates")
    for t in resp.json():
        click.echo(f"  {t['name']}: {t.get('description', '')}")

@cli.command()
@click.argument("input_dir", type=click.Path(exists=True))
@click.option("--kie-template", default=None)
@click.option("--recursive/--no-recursive", default=True)
@click.pass_context
def batch(ctx, input_dir, kie_template, recursive):
    """Submit all documents in a directory."""
    client = ctx.obj["client"]
    extensions = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".tif"}

    path = Path(input_dir)
    files = [f for f in (path.rglob("*") if recursive else path.glob("*"))
             if f.suffix.lower() in extensions]

    click.echo(f"Found {len(files)} documents")

    job_ids = []
    for f in files:
        data = {"kie_template": kie_template} if kie_template else {}
        resp = client.post("/jobs", files={"file": open(f, "rb")}, data=data)
        job_ids.append(resp.json()["job_id"])
        click.echo(f"  Submitted: {f.name} → {resp.json()['job_id']}")

    click.echo(f"\n{len(job_ids)} jobs submitted. Use 'pipeline jobs' to track.")

def _poll_until_done(client, job_id, interval=2.0):
    """Poll job status until terminal state."""
    terminal = {"COMPLETED", "COMPLETED_PARTIAL", "FAILED", "TIMED_OUT"}
    while True:
        resp = client.get(f"/jobs/{job_id}")
        job = resp.json()
        status = job["status"]

        if status == "PENDING":
            click.echo(f"\r⏳ Pending (position {job.get('queue_position', '?')})", nl=False)
        elif status == "PROCESSING":
            click.echo(f"\r⚙️ Processing...", nl=False)
        elif status == "KIE_RUNNING":
            click.echo(f"\r🔍 Extracting info...", nl=False)

        if status in terminal:
            click.echo()
            _print_job(job)
            break

        time.sleep(interval)
```

### 13.3 TUI Client

**Architecture change:** The TUI no longer spawns a CLI subprocess. Instead, it's a Textual app that communicates with the API via HTTP.

```
BEFORE (Current):
  TUI → subprocess(main.py --interactive) → stdin/stdout parsing

AFTER (Target):
  TUI → httpx → FastAPI (localhost:8000)
```

**Key TUI changes:**

| Component             | Before                                    | After                                                         |
| --------------------- | ----------------------------------------- | ------------------------------------------------------------- |
| ProcessBridge         | Subprocess stdin/stdout/stderr management | **Deleted** — replaced by HTTP client                         |
| JobTable              | Polls `jobs.json` file every 1s           | Polls `GET /jobs` via HTTP every 1-2s                         |
| ConfigTree            | Parses `/status` command output text      | Calls `GET /config/presets` and `GET /config/kie-templates`   |
| Preset selector       | Sends `/preset X` to subprocess stdin     | Calls `GET /config/presets` to list, stores selection locally |
| File submission       | Sends file path text to subprocess stdin  | Calls `POST /jobs` with file upload                           |
| Progress/status       | Parses stdout text with regex             | Polls `GET /jobs/{id}`                                        |
| KIE template selector | N/A (didn't exist)                        | **NEW** — dropdown to select KIE template per submission      |

**TUI Data Flow:**

```
User clicks "Process" with selected file + KIE template
  → TUI sends POST /jobs { file, kie_template }
  → TUI receives { job_id, status: PENDING, queue_position }
  → TUI adds row to JobTable
  → TUI polls GET /jobs/{id} every 1s
  → Status updates: PENDING → PROCESSING → KIE_RUNNING → COMPLETED
  → TUI updates JobTable row colors
  → User clicks row → TUI calls GET /jobs/{id}/results → shows in ResultViewer
```

### 13.4 Web UI (Future)

The same API serves a Web UI built with React/Vue/etc. The architecture is identical to TUI — just a different rendering layer.

---

## 14. Configuration Architecture

### 14.1 Two-Tier Config System

```
Tier 1: Pipeline Config (STATIC — set at server startup)
  ┌─────────────────────────────────────────────────────┐
  │ Controls: OCR models, layout models, table models,  │
  │ orientation detection, markdown generation settings  │
  │                                                     │
  │ Source: --preset flag or PIPELINE_PRESET env var     │
  │ Applies to: ALL workers (loaded once at startup)    │
  │ Change: Requires server restart                     │
  │                                                     │
  │ Composed of:                                        │
  │   PipelineConfig    → master switches, strategies   │
  │   LayoutConfig      → layout detection params       │
  │   OrientationConfig → orientation detection params  │
  │   OCRConfig         → OCR engine params             │
  │   TableConfig       → table recognition params      │
  │   MarkdownConfig    → markdown generation params    │
  └─────────────────────────────────────────────────────┘

Tier 2: KIE Config (DYNAMIC — set per job)
  ┌─────────────────────────────────────────────────────┐
  │ Controls: What information to extract, how to       │
  │ prompt the LLM, what regex to pre-extract           │
  │                                                     │
  │ Source: POST /jobs body (template name or inline)    │
  │ Applies to: EACH JOB individually                   │
  │ Change: Every job can have a different config        │
  │                                                     │
  │ Per-job overridable fields:                          │
  │   system_prompt       → LLM instructions            │
  │   extraction_keys     → what fields to extract      │
  │   validation_rules    → field format rules           │
  │   regex_patterns      → regex pre-extraction        │
  │   regex_descriptions  → regex field descriptions    │
  │   force_prompt        → bypass dynamic prompts      │
  │                                                     │
  │ Non-overridable (from global KeyInfoConfig):        │
  │   llm_provider, llm_base_url, model, temperature,  │
  │   max_tokens, timeout, retries, etc.                │
  └─────────────────────────────────────────────────────┘
```

### 14.2 Config Loading at Startup

```python
# Server startup sequence (in PipelineManager.__init__)

1. Load pipeline preset:
     config = load_config(preset="high_quality")
     # Returns: { pipeline: PipelineConfig, layout: LayoutConfig,
     #            ocr: OCRConfig, table: TableConfig, ... }

2. Extract global KIE config for ResultReceiver:
     global_kie_config = config["key_info"]  # KeyInfoConfig instance
     # This provides LLM connection settings (provider, URL, model)

3. Disable KIE in worker config:
     config["pipeline"].use_key_info_extraction = False
     # Workers produce markdown only — KIE runs in ResultReceiver

4. Pass config to WorkerPool:
     worker_pool = WorkerPool(num_workers=N, pipeline_config=config, ...)

5. Pass global_kie_config to ResultReceiver:
     receiver = ResultReceiver(global_kie_config=global_kie_config, ...)
```

---

## 15. Implementation Challenges & Solutions

### 15.1 Windows "Spawn" Overhead

**Challenge:** On Windows, `multiprocessing` uses the `spawn` start method. Creating a new process is expensive (seconds) because it re-imports all libraries (Torch, Paddle, etc.) and re-loads models into VRAM.

**Solution:**

- **Do NOT implement dynamic scaling** (spawning/killing per job)
- Use a **Fixed "Warm" Pool**: Start N workers at application launch and keep them alive
- If the user wants to change N, the system must gracefully drain the queue, stop all workers, and restart the pool
- Expose this as a server restart, not a hot-reload

### 15.2 SQLite Concurrency

**Challenge:** The Dispatcher (writing PENDING) and Result Receiver (writing COMPLETED), plus API readers, may hit SQLite's `database is locked` error under load.

**Solution:**

- Enable **WAL Mode**: `PRAGMA journal_mode=WAL;` — allows simultaneous readers and one writer
- Set **busy timeout**: `PRAGMA busy_timeout=5000;` — retries for up to 5 seconds
- Keep transactions short (single INSERT/UPDATE per call)
- Both Dispatcher and ResultReceiver run in the main process — they naturally serialize writes

### 15.3 Queue Serialization ("The Pickle Tax")

**Challenge:** Passing large objects through `multiprocessing.Queue` requires pickling, which slows down throughput.

**Solution:**

- **Pass references, not data**
- InputQueue: `{ job_id, input_path, output_dir, kie_config }` — small dict
- ResultQueue: `{ job_id, status, output_dir, markdown_path, kie_config, error }` — small dict
- Workers read files from disk, write results to disk

### 15.4 Flow Control & Backpressure

**Challenge:** If the API accepts thousands of documents instantly, the InputQueue explodes.

**Solution:**

- Implement a **Bounded Queue** (default max size 100)
- If queue is full, Dispatcher raises `QueueFullError`
- API catches this and returns `HTTP 503 Service Unavailable`
- Client can retry with exponential backoff

### 15.5 Error Handling & Zombie Processes

**Challenge:** If a worker crashes (segfault in C++ lib), the job is lost in limbo (PROCESSING forever).

**Solution:**

- **Worker health check**: `PipelineManager` periodically calls `WorkerPool.health_check()`. If a worker dies, restart it.
- **Stale job detection**: `JobStore.detect_stale_jobs()` finds jobs stuck in PROCESSING > 1 hour → marks `TIMED_OUT`
- **Result Receiver resilience**: If ResultReceiver thread dies, PipelineManager restarts it

### 15.6 KIE Concurrency

**Challenge:** The ResultReceiver runs KIE sequentially (one job at a time). This could be a bottleneck if KIE takes long.

**Solution:**

- ResultReceiver can use a `ThreadPoolExecutor` internally (e.g., max 4 concurrent KIE calls)
- Since KIE is mostly I/O bound (HTTP call to LLM server), threading is appropriate
- The LLM server handles its own concurrency
- Thread count should be configurable

### 15.7 Server Must Be Running

**Challenge:** All clients require the API server to be running. CLI users might forget to start it.

**Solution:**

- Provide a `pipeline server start` command that launches the FastAPI server
- Provide a `pipeline server start --daemon` for background mode
- CLI submit commands check server health first: `GET /health`
- If server is unreachable, CLI prints: "Server not running. Start with: pipeline server start"
- Consider a "standalone" mode for simple one-off processing that starts a temporary server, processes, and exits

---

## 16. Migration Plan (Phased)

### Phase 0: Foundation (No Breaking Changes)

**Goal:** Set up SQLite job store and queue infrastructure alongside existing code.

| Task                      | File                         | Description                                                        |
| ------------------------- | ---------------------------- | ------------------------------------------------------------------ |
| Create `queue.py`         | `pipeline/core/queue.py`     | `JobPayload`, `JobResult`, `InputQueue`, `ResultQueue` dataclasses |
| Create `job_store.py`     | `pipeline/core/job_store.py` | SQLite-backed job persistence (replaces `job_manager.py`)          |
| Add `kie_templates` table | `pipeline/core/job_store.py` | Store reusable KIE configs in SQLite                               |
| Add `httpx` dependency    | `requirements.txt`           | HTTP client for CLI/TUI                                            |
| Add `click` dependency    | `requirements.txt`           | CLI framework for new CLI client                                   |

**Tests:** Unit tests for `JobStore` (CRUD, WAL mode, crash recovery) and queue classes.

### Phase 1: Core Pipeline Manager

**Goal:** Build the unified orchestrator that replaces `ProcessManager` and `BatchKIEManager`.

| Task                         | File                                | Description                                                       |
| ---------------------------- | ----------------------------------- | ----------------------------------------------------------------- |
| Create `dispatcher.py`       | `pipeline/core/dispatcher.py`       | Job validation + enqueue                                          |
| Create `worker_pool.py`      | `pipeline/core/worker_pool.py`      | Fixed warm pool + `worker_func`                                   |
| Create `result_receiver.py`  | `pipeline/core/result_receiver.py`  | Result handling + per-job KIE                                     |
| Create `pipeline_manager.py` | `pipeline/core/pipeline_manager.py` | Ties Dispatcher + WorkerPool + ResultReceiver + JobStore together |
| Migrate KIE templates        | `scripts/migrate_kie_templates.py`  | Extract KIE configs from existing presets → SQLite                |

**`PipelineManager` pseudocode:**

```python
# pipeline/core/pipeline_manager.py

class PipelineManager:
    """
    Top-level orchestrator. Owns all infrastructure components.
    Created once at server startup, stopped at shutdown.
    """

    def __init__(
        self,
        pipeline_preset: str = "high_quality",
        num_workers: int = 1,
        db_path: str = "output/pipeline_jobs.db",
        queue_maxsize: int = 100,
    ):
        # Load config
        self.config = load_config(preset=pipeline_preset)
        self.global_kie_config = self.config["key_info"]

        # Disable KIE in worker config
        self.config["pipeline"].use_key_info_extraction = False

        # Create infrastructure
        self.job_store = JobStore(db_path)
        self._input_queue = InputQueue(maxsize=queue_maxsize)
        self._result_queue = ResultQueue()

        self.dispatcher = Dispatcher(self.job_store, self._input_queue)
        self.worker_pool = WorkerPool(
            num_workers=num_workers,
            pipeline_config=self.config,
            input_queue=self._input_queue,
            result_queue=self._result_queue,
        )
        self.result_receiver = ResultReceiver(
            result_queue=self._result_queue,
            job_store=self.job_store,
            global_kie_config=self.global_kie_config,
        )

        self.queue_maxsize = queue_maxsize
        self._health_thread = None

    def start(self):
        """Start all components."""
        self.worker_pool.start()
        self.result_receiver.start()
        self._start_health_monitor()

    def stop(self):
        """Gracefully stop all components."""
        self.worker_pool.stop()
        self.result_receiver.stop()
        if self._health_thread:
            self._health_thread.join(timeout=5)

    def _start_health_monitor(self):
        """
        Periodic health check thread:
        - Detects dead workers → restarts them
        - Detects stale jobs → marks TIMED_OUT
        - Runs every 60 seconds
        """
        import threading

        def monitor():
            while not self._stop_event.is_set():
                # Check worker health
                health = self.worker_pool.health_check()
                if health["dead_workers"]:
                    # Log warning, consider restart
                    pass

                # Check for stale jobs
                stale = self.job_store.detect_stale_jobs(max_age_seconds=3600)
                for job_id in stale:
                    self.job_store.update_status(job_id, JobStatus.TIMED_OUT)

                self._stop_event.wait(60)

        self._stop_event = threading.Event()
        self._health_thread = threading.Thread(target=monitor, daemon=True)
        self._health_thread.start()
```

### Phase 2: API Rewrite

**Goal:** Rewrite FastAPI endpoints to use `PipelineManager`.

| Task                    | File                     | Description                                     |
| ----------------------- | ------------------------ | ----------------------------------------------- |
| Rewrite `api/main.py`   | `pipeline/api/main.py`   | Use PipelineManager, add KIE template endpoints |
| Rewrite `api/models.py` | `pipeline/api/models.py` | Updated Pydantic models with queue info         |
| Update `run_api.py`     | `run_api.py`             | Pass num_workers, db_path as args               |

**Verification:** Test all endpoints with `httpx` or `curl`. Verify job lifecycle PENDING → PROCESSING → KIE_RUNNING → COMPLETED.

### Phase 3: CLI Client

**Goal:** Build the new HTTP-based CLI client.

| Task                   | File                           | Description                                  |
| ---------------------- | ------------------------------ | -------------------------------------------- |
| Create `cli_client.py` | `pipeline/cli_client.py`       | `click`-based CLI that talks to API via HTTP |
| Create `server.py`     | `pipeline/server.py`           | Server start/stop commands                   |
| Update entry point     | `setup.py` or `pyproject.toml` | Register `pipeline` CLI command              |

**Old files to deprecate:** `main.py` (CLI entry), `cli.py` (arg parsing)

### Phase 4: TUI Rewrite

**Goal:** Rewrite TUI to use HTTP instead of subprocess IPC.

| Task                      | File                                   | Description                                   |
| ------------------------- | -------------------------------------- | --------------------------------------------- |
| Remove `bridge.py`        | `pipeline/tui/bridge.py`               | **DELETE** — no more subprocess IPC           |
| Rewrite `app.py`          | `pipeline/tui/app.py`                  | Use `httpx` async client to talk to API       |
| Update `JobTable`         | `pipeline/tui/widgets/job_table.py`    | Poll `GET /jobs` instead of reading JSON file |
| Add KIE template selector | `pipeline/tui/widgets/kie_selector.py` | **NEW** — dropdown for KIE templates          |
| Update `ConfigTree`       | `pipeline/tui/widgets/config_tree.py`  | Read from API instead of parsing text         |

### Phase 5: WebSocket (Optional Enhancement)

**Goal:** Real-time push updates instead of polling.

| Task                   | File                               | Description                            |
| ---------------------- | ---------------------------------- | -------------------------------------- |
| Create `ws_manager.py` | `pipeline/api/ws_manager.py`       | WebSocket connection manager           |
| Add WS endpoint        | `pipeline/api/main.py`             | `WS /ws?job_id=...`                    |
| Add status callbacks   | `pipeline/core/result_receiver.py` | Notify on status change                |
| Update TUI             | `pipeline/tui/app.py`              | WebSocket client for real-time updates |

### Phase 6: Webhook Notifications

**Goal:** Notify external systems on job completion.

| Task                      | File                               | Description                              |
| ------------------------- | ---------------------------------- | ---------------------------------------- |
| Already in ResultReceiver | `pipeline/core/result_receiver.py` | `_fire_webhook()` method                 |
| Add retry logic           | `pipeline/core/result_receiver.py` | Exponential backoff for webhook delivery |

### Phase 7: Config Builder UI & Advanced Features

**Goal:** Web UI for creating KIE templates, config management.

(Refer to `API_INTEGRATION_ROADMAP.md` Phase 5 for details — that spec is still valid for this phase.)

---

## 17. File-Level Refactoring Map

### 17.1 New Files to Create

| File                                   | Purpose                        | Phase |
| -------------------------------------- | ------------------------------ | ----- |
| `pipeline/core/queue.py`               | Queue dataclasses and wrappers | 0     |
| `pipeline/core/job_store.py`           | SQLite job persistence         | 0     |
| `pipeline/core/dispatcher.py`          | Job validation + enqueue       | 1     |
| `pipeline/core/worker_pool.py`         | Fixed warm worker pool         | 1     |
| `pipeline/core/result_receiver.py`     | Result handling + per-job KIE  | 1     |
| `pipeline/core/pipeline_manager.py`    | Top-level orchestrator         | 1     |
| `pipeline/cli_client.py`               | HTTP-based CLI                 | 3     |
| `pipeline/server.py`                   | Server start/stop              | 3     |
| `pipeline/tui/widgets/kie_selector.py` | KIE template dropdown          | 4     |
| `pipeline/api/ws_manager.py`           | WebSocket manager              | 5     |

### 17.2 Files to Modify

| File                                    | Change                                 | Phase |
| --------------------------------------- | -------------------------------------- | ----- |
| `pipeline/api/main.py`                  | Rewrite to use PipelineManager         | 2     |
| `pipeline/api/models.py`                | Updated response models                | 2     |
| `pipeline/tui/app.py`                   | HTTP client instead of subprocess      | 4     |
| `pipeline/tui/widgets/job_table.py`     | Poll API instead of JSON file          | 4     |
| `pipeline/stages/key_info_extractor.py` | Ensure stateless per-call (already is) | 1     |
| `run_api.py`                            | Updated startup args                   | 2     |
| `requirements.txt`                      | Add httpx, click                       | 0     |

### 17.3 Files to Delete (After Migration)

| File                                       | Reason                                                                | Phase |
| ------------------------------------------ | --------------------------------------------------------------------- | ----- |
| `pipeline/core/job_manager.py`             | Replaced by `job_store.py` (SQLite)                                   | 1     |
| `pipeline/core/mp_handler.py`              | Replaced by `worker_pool.py` + `result_receiver.py` + `dispatcher.py` | 1     |
| `pipeline/tui/bridge.py`                   | No more subprocess IPC                                                | 4     |
| `pipeline/interactive/input_controller.py` | No more stdin management                                              | 4     |
| `pipeline/modes/serial.py`                 | Unified under PipelineManager (N=1 worker)                            | 3     |
| `pipeline/modes/auto.py`                   | Replaced by batch submit via CLI/API                                  | 3     |
| `pipeline/modes/interactive.py`            | Replaced by TUI + CLI clients                                         | 4     |
| `pipeline/main.py`                         | Replaced by `cli_client.py` + `server.py`                             | 3     |
| `pipeline/cli.py`                          | Replaced by `cli_client.py` (click-based)                             | 3     |
| `pipeline/interactive/session_manager.py`  | No more in-process session state                                      | 4     |
| `pipeline/interactive/command_handler.py`  | No more command parsing                                               | 4     |
| `Async_Pipeline_Architecture.md`           | Superseded by this document                                           | 0     |
| `GPT-prototype.md`                         | Superseded by this document                                           | 0     |

### 17.4 Files That Don't Change

| File                                      | Reason                                                                                                      |
| ----------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| `pipeline/core/enhanced_core.py`          | EnhancedPipeline is still the processing engine inside workers                                              |
| `pipeline/core/steps/*.py`                | Step executors (input_loader, image_processor, layout_executor, ocr_executor, table_executor) are unchanged |
| `pipeline/stages/key_info_extractor.py`   | Already stateless per-call — just receives config and processes                                             |
| `pipeline/stages/markdown_generator.py`   | Unchanged                                                                                                   |
| `pipeline/stages/layout_postprocessor.py` | Unchanged                                                                                                   |
| `configs/*.py`                            | Config dataclasses unchanged (KeyInfoConfig, PipelineConfig, etc.)                                          |
| `configs/presets/*.py`                    | Preset factories unchanged (they produce config objects)                                                    |

---

## 18. Anti-Patterns to Avoid

These are explicit **DON'T** rules. If you find yourself doing any of these during implementation, stop and reconsider.

| ❌ Don't                                        | ✅ Do Instead                                             | Why                                                 |
| ----------------------------------------------- | --------------------------------------------------------- | --------------------------------------------------- |
| CLI directly tailing worker logs                | CLI polls `GET /jobs/{id}` for status                     | Workers are isolated; clients query the API         |
| Workers pushing WebSocket updates               | ResultReceiver notifies WebSocket manager                 | Workers have no knowledge of clients                |
| IPC pipes between processes                     | `mp.Queue` for work distribution only                     | Pipes are fragile and bidirectional complexity      |
| One giant Python process with threads           | Separate processes for workers, thread for ResultReceiver | GIL prevents true parallelism for CPU work          |
| Passing PDFs through queues                     | Pass file paths (references)                              | Pickle tax is massive for binary data               |
| TUI parsing CLI stdout for state                | TUI calls HTTP API                                        | Text parsing is heuristic and fragile               |
| Creating a new worker per job                   | Fixed warm pool, reuse workers                            | Windows spawn overhead is 5-10 seconds              |
| Storing job state in memory only                | SQLite with WAL mode                                      | Crash = all state lost                              |
| Sharing `KeyInfoExtractor` instance across jobs | Create per-job instance in ResultReceiver                 | Enables per-job config without thread-safety issues |
| Making the CLI import `EnhancedPipeline`        | CLI is a thin HTTP client                                 | Decouples client from processing engine             |
| Dynamic worker scaling                          | Fixed pool size, restart to change                        | Simplicity, Windows compatibility                   |
| Using `requests` library                        | Use `httpx` (async-capable, modern)                       | Better async support for TUI and API internals      |
| Global mutable state (`process_manager = None`) | `PipelineManager` owns everything, passed explicitly      | Testable, no hidden state                           |

---

## Appendix A: Dependency Changes

```
# requirements.txt additions

httpx>=0.27.0          # HTTP client for CLI, TUI, webhooks
click>=8.0.0           # CLI framework (replaces argparse)
```

SQLite is part of Python's standard library — no additional dependency needed.

## Appendix B: Environment Variables

| Variable                 | Default                   | Description                          |
| ------------------------ | ------------------------- | ------------------------------------ |
| `PIPELINE_API_URL`       | `http://localhost:8000`   | API server URL (for CLI/TUI clients) |
| `PIPELINE_PRESET`        | `high_quality`            | Pipeline config preset for workers   |
| `PIPELINE_DB_PATH`       | `output/pipeline_jobs.db` | SQLite database path                 |
| `PIPELINE_NUM_WORKERS`   | `1`                       | Number of worker processes           |
| `PIPELINE_QUEUE_MAXSIZE` | `100`                     | Max input queue size (backpressure)  |
| `PIPELINE_HOST`          | `0.0.0.0`                 | API server bind host                 |
| `PIPELINE_PORT`          | `8000`                    | API server bind port                 |

## Appendix C: Quick Reference — Job Submission Variations

```bash
# CLI: Submit with default KIE (generic extraction)
pipeline submit invoice.pdf

# CLI: Submit with a named KIE template
pipeline submit invoice.pdf --kie-template vehicle_document

# CLI: Submit with a custom KIE config file
pipeline submit invoice.pdf --kie-config my_extraction.json

# CLI: Submit without waiting
pipeline submit invoice.pdf --no-wait

# CLI: Batch submit a directory
pipeline batch ./input/documents/ --kie-template order_document

# CLI: Check status
pipeline status a1b2c3d4-...

# CLI: List jobs
pipeline jobs --status PENDING

# CLI: View queue
pipeline queue

# CLI: List KIE templates
pipeline templates

# API: Submit with upload + template
curl -X POST http://localhost:8000/jobs \
  -F "file=@invoice.pdf" \
  -F "kie_template=vehicle_document"

# API: Submit with inline KIE config
curl -X POST http://localhost:8000/jobs \
  -F "file=@contract.pdf" \
  -F 'kie_config={"system_prompt":"Extract parties","extraction_keys":["party_a","party_b"]}'
```
