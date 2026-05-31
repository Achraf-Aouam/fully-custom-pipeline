# Fully Custom Pipeline

OCR + layout + table extraction + KIE pipeline with three client surfaces:

- FastAPI backend (`pipeline.api.main`)
- CLI client (`pipeline.cli_client`)
- Textual TUI (`pipeline.tui`)

> **Public release notice.** This is the public, sanitized version of a private
> project. It contains the full pipeline, configuration, experiment code, and
> tests, but **no private data or proprietary model weights**:
>
> - Source documents and datasets are **not included**. The confidence-model
>   dataset under `experiments/confidence_v2/data/` is replaced with a
>   placeholder describing the expected layout, and the experiment code keeps
>   only methodology (no raw documents).
> - Fine-tuned model weights and the `llms/` directory are **omitted** — bring
>   your own GGUF models (see *Prerequisites*). The example filename
>   `ft_Qwen2.5-0.5B-Instruct.Q4_K_M.gguf` is illustrative.
> - Document-type presets and corpus labels (`vehicle_document`,
>   `order_document`, `invoice_document`, `logistics`, …) are **generic
>   placeholders** that stand in for the original domain-specific document
>   types. Rename or add presets in `configs/presets/` for your own documents.
>
> Everything required to run the pipeline on your own documents is included.

This README is intentionally split into two parts:

1. **Operator guide**: how to install, run, submit, monitor, export.
2. **Architecture guide**: internals, queues, workers, storage, and data flow.

## Table of Contents

- [Part 1: Run and Use the Project](#part-1-run-and-use-the-project)
- [1. Prerequisites](#1-prerequisites)
- [2. Install](#2-install)
- [3. Quick Start (recommended sequence)](#3-quick-start-recommended-sequence)
- [4. How to run the API (and when to use each method)](#4-how-to-run-the-api-and-when-to-use-each-method)
- [5. `run_api.py` vs CLI server start](#5-run_apipy-vs-cli-server-start)
- [6. CLI usage](#6-cli-usage)
- [7. TUI usage](#7-tui-usage)
- [8. Populate and manage KIE templates](#8-populate-and-manage-kie-templates)
- [9. API usage quick reference](#9-api-usage-quick-reference)
- [10. Output locations](#10-output-locations)
- [11. Scripts](#11-scripts)
- [12. Troubleshooting](#12-troubleshooting)
- [Part 2: Architecture (Detailed)](#part-2-architecture-detailed)
- [1. High-level runtime](#1-high-level-runtime)
- [2. Process and thread model](#2-process-and-thread-model)
- [3. Job lifecycle](#3-job-lifecycle)
- [4. Queue design](#4-queue-design)
- [5. Storage model (SQLite)](#5-storage-model-sqlite)
- [6. KIE and continuous-learning flow](#6-kie-and-continuous-learning-flow)
- [7. Worker processing pipeline internals](#7-worker-processing-pipeline-internals)
- [8. API details that matter operationally](#8-api-details-that-matter-operationally)
- [9. Config and preset system](#9-config-and-preset-system)
- [10. Extension points](#10-extension-points)
- [11. Data augmentation pipeline](#11-data-augmentation-pipeline)
- [12. Additional project docs](#12-additional-project-docs)

---

## Part 1: Run and Use the Project

### 1. Prerequisites

- Python `>=3.10`
- Windows/Linux shell
- Poppler installed and on PATH (required for PDF conversion via `pdf2image`)
- Project dependencies installed from `requirements.txt`
- Optional but recommended for KIE:
  - `llama-server` (from `llama.cpp`)
  - Local GGUF model (example used by this project):
    - `ft_Qwen2.5-0.5B-Instruct.Q4_K_M.gguf`

### 2. Install

```bash
python -m venv myvenv
# Windows:
.\myvenv\Scripts\activate
# Linux/macOS:
# source myvenv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Note (force reinstall, bypass dependency resolution):

```bash
python -m pip install --force-reinstall --no-deps -r requirements.txt
```

Use this only when you intentionally want exact pinned versions from `requirements.txt` and do not want pip to re-resolve transitive dependencies.

Optional CLI entrypoint install:

```bash
python -m pip install -e .
```

If editable install fails, always use `python -m pipeline.cli_client ...`.

### 3. Quick Start (recommended sequence)

```bash
# 1) Optional: populate DB KIE templates from built-in presets
#    You can skip this if you only want built-in preset-backed `kie_template`
#    submissions; those now work on a clean DB too.
python -m scripts.migrate_kie_templates

# 2) Start llama.cpp server (required for KIE extraction)
llama-server.exe -m ft_Qwen2.5-0.5B-Instruct.Q4_K_M.gguf -c 16384 -np 4 -cb -t 8 -ngl 0

# 3) Start API server
python run_api.py --preset vehicle_document --num-workers 1

# 4A) Start TUI client
python -m pipeline.tui

# 4B) Or use CLI client
python -m pipeline.cli_client interactive
```

### 4. How to run the API (and when to use each method)

You have three valid launch paths.

#### A. `pipeline.cli_client server start` (best for lifecycle commands)

```bash
python -m pipeline.cli_client server start --preset vehicle_document --workers 1
python -m pipeline.cli_client server status
python -m pipeline.cli_client server stop
```

Daemon mode (PID-managed):

```bash
python -m pipeline.cli_client server start --preset vehicle_document --workers 1 --daemon
```

Behavior:

- Creates `output/server.pid` in daemon mode.
- Supports start/stop/status workflow.
- `--workers` is passed to `uvicorn --workers` and also to `PIPELINE_NUM_WORKERS`.

Important note on `--workers` here:

- Increasing `--workers` can multiply total processes and memory usage because it affects both:
  - number of uvicorn processes
  - number of internal pipeline workers per process
- For most local setups, start with `--workers 1`.

#### B. `run_api.py` (best for direct local development)

```bash
python run_api.py --preset vehicle_document --num-workers 1 --db-path output/pipeline_jobs.db --queue-maxsize 100
```

Behavior:

- Thin wrapper that sets env vars and runs `uvicorn.run(...)`.
- No PID management.
- No daemon helpers.
- Exposes `--db-path` and `--queue-maxsize` directly.

#### C. Raw `uvicorn` (best when you already manage env/process)

```bash
set PIPELINE_PRESET=vehicle_document
set PIPELINE_NUM_WORKERS=1
set PIPELINE_DB_PATH=output\pipeline_jobs.db
set PIPELINE_QUEUE_MAXSIZE=100
uvicorn pipeline.api.main:app --host 0.0.0.0 --port 8000
```

Use this when running under a supervisor/container system.

### 5. `run_api.py` vs CLI server start

| Topic | `python run_api.py` | `python -m pipeline.cli_client server start` |
|---|---|---|
| Start API | Yes | Yes |
| Stop/Status commands | No | Yes (`server stop/status`) |
| Daemon mode | No | Yes (`--daemon`) |
| PID file | No | Yes (`output/server.pid`) |
| Set DB path | Yes (`--db-path`) | Not exposed directly |
| Set queue max size | Yes (`--queue-maxsize`) | Not exposed directly |
| Uvicorn worker processes | Single process by default | Controlled by `--workers` |

### 6. CLI usage

Global form:

```bash
python -m pipeline.cli_client [--api-url http://localhost:8000] <command> ...
```

Commands:

- `submit <input_path>`
- `status <job_id>`
- `jobs [--status ...] [--limit ...]`
- `queue`
- `templates`
- `batch <input_dir>`
- `interactive`
- `server start|stop|status`

Examples:

```bash
python -m pipeline.cli_client submit input\document.pdf --wait
python -m pipeline.cli_client submit input\document.pdf --kie-template vehicle_document --no-wait
python -m pipeline.cli_client jobs --limit 20
python -m pipeline.cli_client queue
python -m pipeline.cli_client templates
python -m pipeline.cli_client status <job_id>
```

Use server-side path instead of upload:

```bash
python -m pipeline.cli_client submit input\document.pdf --use-input-path
```

Interactive mode commands:

- `/quit`: exit
- `/preset`: list template names
- `/preset <name>`: set active preset
- `/preset none`: clear active preset

Interactive mode saves finished results under:

- `output/<session_timestamp>/.../document.md`
- `output/<session_timestamp>/.../result.json`

### 7. TUI usage

Start:

```bash
python -m pipeline.tui
```

What it does:

- Connects to API (`PIPELINE_API_URL` or `http://localhost:8000`)
- Lists DB templates from `/config/kie-templates`
- Submits files/directories
- Tracks jobs
- Shows KIE results for selected jobs
- Listens on WebSocket `/ws` (if `websockets` package installed)

Important:

- built-in presets are exposed through `/config/presets`
- `/config/kie-templates` only shows DB-saved templates
- built-in preset-backed `kie_template` submission still works even if the DB template
  list is empty

TUI local presets:

- Stored at `~/.pipeline_kie_presets.json`
- Sent as inline `kie_config` per job
- Not written to DB unless saved to DB explicitly

### 8. Populate and manage KIE templates

#### A. Populate DB templates from built-in presets

```bash
python -m scripts.migrate_kie_templates
```

This migrates templates for preset names currently in `ConfigLoader.PRESET_MAP`:

- `high_quality`
- `fast`
- `balanced`
- `custom`
- `vehicle_document`
- `order_document`
- `order_document2`
- `new_vehicle_document`
- `order_document3`
- `invoice_document`

It writes to default DB: `output/pipeline_jobs.db`.

Use this when you want preset templates to appear in `/config/kie-templates` or in DB-backed
clients. It is not required for clean-DB `POST /jobs` tests that use built-in preset names.

#### B. Create/update template through API

```bash
curl -X POST "http://localhost:8000/config/kie-templates" ^
  -F "name=invoice_extractor" ^
  -F "description=Invoice fields" ^
  -F "extraction_keys=[\"invoice_number\",\"total_amount\"]" ^
  -F "validation_rules={}" ^
  -F "regex_patterns={}" ^
  -F "regex_descriptions={}" ^
  -F "force_prompt={}"
```

#### C. Create template in TUI

- Open TUI
- Click `Add Preset`
- Choose:
  - `Save to DB` (shared)
  - `Save to Local` (machine only)

### 9. API usage quick reference

Base URL: `http://localhost:8000`  
Swagger UI: `GET /docs`

Core endpoints:

- `GET /health`
- `POST /jobs`
- `GET /jobs`
- `GET /jobs/{job_id}`
- `GET /jobs/{job_id}/results`
- `GET /jobs/{job_id}/download/{filename}`
- `GET /jobs/{job_id}/source-file`
- `PATCH /jobs/{job_id}/review`
- `POST /jobs/{job_id}/supervision-events`
- `GET /jobs/pending-review`
- `GET /queue/stats`
- `GET /admin/datasets/status`
- `POST /datasets/raw/exports`
- `GET /datasets/raw/exports/{snapshot_id}`
- `GET /datasets/raw/exports/{snapshot_id}/download`
- `GET /datasets/augmented`
- `GET /datasets/augmented/{dataset_version_id}`
- `GET /datasets/augmented/{dataset_version_id}/download`
- `GET /config/presets`
- `GET /config/kie-templates`
- `POST /config/kie-templates`
- `DELETE /config/kie-templates/{name}`
- `WS /ws`

Submit example:

```bash
curl -X POST "http://localhost:8000/jobs" -F "file=@input/document.pdf" -F "kie_template=vehicle_document"
```

Submit example with explicit API-side KIE enablement and no stored template:

```bash
curl -X POST "http://localhost:8000/jobs" ^
  -F "file=@input/document.pdf" ^
  -F "run_kie=true"
```

Get result example:

```bash
curl "http://localhost:8000/jobs/<job_id>/results"
```

### 10. Output locations

Default paths used by runtime:

- Uploaded files: `input/uploads/`
- Canonical artifact storage: `output/artifacts/`
- Per-job outputs: `output/jobs/<job_id>/`
- Job DB: `output/pipeline_jobs.db`
- Daemon PID: `output/server.pid`

Typical files inside `output/jobs/<job_id>/`:

- `document.md` (derived convenience copy of the canonical markdown artifact)
- `key_info.json` (derived convenience copy of the current canonical truth)
- `pipeline_results.json`
- per-page intermediates under `page_<n>/...` depending on config

Canonical records now live in SQLite + `output/artifacts/`:

- `documents` track the source file and ingest metadata
- `artifacts` register source files, markdown, raw LLM payloads, token logprobs, export bundles, and dataset files by `storage_uri`
- `extraction_runs` and `extraction_outputs` hold lineage for KIE outputs
- `supervision_events` capture append-only review/correction history
- `dataset_export_snapshots`, `dataset_versions`, and `dataset_items` support raw export and augmented dataset registration

### 11. Scripts

#### `scripts/migrate_kie_templates.py`

- Purpose: bootstrap the DB-backed KIE templates table from preset configs.
- This is optional for built-in preset-backed `POST /jobs` testing on a clean DB, but
  still useful when you want templates listed/editable through DB-backed clients.
- Command:

```bash
python -m scripts.migrate_kie_templates
```

Target a specific fresh DB during verification:

```bash
python -m scripts.migrate_kie_templates --db-path output/pipeline_jobs.db
```

#### `scripts/export_cl_data.py`

- Purpose: create raw lineage export snapshots backed by the dataset export service.
- Output is a zip bundle containing `manifest.json` and `rows.jsonl`.

Examples:

```bash
python scripts/export_cl_data.py --db-path output/pipeline_jobs.db
python scripts/export_cl_data.py --db-path output/pipeline_jobs.db --only-reviewed
python scripts/export_cl_data.py --db-path output/pipeline_jobs.db --augmentation-eligible-only
```

#### Fresh dev reset

When old dev jobs no longer matter, reset generated runtime state and rebuild the fresh lineage DB:

```bash
Remove-Item -Recurse -Force output\jobs, output\artifacts, input\uploads
Remove-Item -Force output\pipeline_jobs.db
# Optional: seed DB-backed KIE templates for TUI/API listing
python -m scripts.migrate_kie_templates --db-path output/pipeline_jobs.db
```

Then start the API and submit documents normally. CLI and TUI trigger KIE by sending
`kie_template` or `kie_config`; the raw API also supports `run_kie=true` for explicit
template-less enablement.

#### `scripts/benchmark_pipeline.py`

- Purpose: direct throughput benchmark over a PDF directory.
- Command:

```bash
python scripts/benchmark_pipeline.py --input-dir "input/VEHICLE/SAMPLEVIN00000001" --label baseline --preset high_quality
```

#### `scripts/optimize_pipeline.py`

- Purpose: parameter sweep (`num_workers`, OCR batch sizes, rec inference workers) and ranking report.
- Command shape:

```bash
python scripts/optimize_pipeline.py --input-dir input/logistics --preset high_quality --min-docs 10
```

### 12. Troubleshooting

- `ModuleNotFoundError` for runtime libs (e.g. `onnxruntime`): install `requirements.txt` in active venv.
- PDF processing fails: verify Poppler is installed and on PATH.
- KIE missing in results: ensure llama server is running and reachable at configured KIE base URL.
- Queue full errors (`503`): increase `--queue-maxsize` (run_api/uvicorn env path), or reduce submission rate.
- No templates listed: run migration script, or create templates through TUI/API.

---

## Part 2: Architecture (Detailed)

### 1. High-level runtime

```text
Client (CLI/TUI/API caller)
        |
        v
FastAPI (pipeline.api.main)
        |
        v
PipelineManager
  - Dispatcher ---------> InputQueue (bounded)
  - WorkerPool ----------> ResultQueue (unbounded)
  - StatusReceiver <----- StatusQueue (worker events)
  - ResultReceiver ------> JobStore (SQLite)
        |
        +--> WebSocket broadcast (/ws)
        +--> Optional webhook callback
```

### 2. Process and thread model

FastAPI process owns:

- `PipelineManager`
- SQLite `JobStore`
- `Dispatcher` (submits jobs, validates payload)
- `StatusReceiver` thread
- `ResultReceiver` thread

Worker layer:

- `WorkerPool` spawns `N` Python worker processes.
- Each worker loads heavy models once via `EnhancedPipeline`.
- Workers do OCR/layout/table + markdown generation.

Important design choice:

- Workers do **not** write SQLite.
- Main process is the single writer (through receivers/store), which avoids DB write contention.

### 3. Job lifecycle

State machine:

```text
PENDING -> PROCESSING -> KIE_RUNNING -> COMPLETED
                     \-> FAILED
KIE_RUNNING -> COMPLETED_PARTIAL
PROCESSING/KIE_RUNNING -> INTERRUPTED (restart recovery)
PROCESSING/KIE_RUNNING -> TIMED_OUT (stale job monitor)
```

Lifecycle notes:

- `Dispatcher.submit(...)` creates a DB row and enqueues `JobPayload`.
- Worker emits `JobEvent("started")`; `StatusReceiver` marks `PROCESSING`.
- Worker emits `JobResult`:
  - `failed` -> `FAILED`
  - `success` -> `ResultReceiver` may run KIE
- `ResultReceiver` runs KIE in main process thread and writes `key_info.json`.

### 4. Queue design

- `InputQueue` (bounded): backpressure, raises `QueueFullError`, maps to API `503`.
- `ResultQueue` (unbounded): worker completion channel, should not block worker progression.
- `StatusQueue` (unbounded): low-volume status events such as worker start.

### 5. Storage model (SQLite)

`JobStore` maintains:

- `jobs`
- `documents`
- `artifacts`
- `extraction_runs`
- `extraction_outputs`
- `supervision_events`
- `kie_templates`
- `dataset_export_snapshots`
- `dataset_versions`
- `dataset_items`
- `pipeline_runs`
- `step_runs`
- `model_invocations`

On store initialization:

- Enables WAL and busy timeout.
- Enables SQLite foreign keys.
- Verifies `schema_meta.schema_version == lineage_v2`.
- Fails fast on legacy databases without `schema_meta` so old dev DBs are explicitly deleted once instead of silently reused.
- Performs crash recovery:
  - marks `PROCESSING`/`KIE_RUNNING` rows as `INTERRUPTED`.

Operational vs canonical storage:

- `jobs` is the operational queue/status table.
- `documents` + `artifacts` + `extraction_*` + `supervision_events` are the canonical lineage model.
- `output/artifacts/` is the canonical file-backed artifact store.
- `output/jobs/<job_id>/document.md` and `key_info.json` are convenience outputs derived from canonical records.

### 6. KIE and continuous-learning flow

KIE configuration sources (per job):

1. Template name (`kie_template`) resolved from DB first, then from built-in presets if no DB template exists.
2. Inline JSON (`kie_config`) sent by client.
3. Explicit API enablement with `run_kie=true` when no template/config is supplied.
4. Merged with global `KeyInfoConfig` in `ResultReceiver`.

KIE execution:

- `ResultReceiver` runs `KeyInfoExtractor` after markdown is ready.
- Registers:
  - markdown artifact
  - extraction run metadata
  - raw LLM response artifact
  - optional token-logprob artifact
  - `ORIGINAL_LLM_OUTPUT`
  - initial `CURRENT_CANONICAL_TRUTH`
- Writes `key_info.json` as a derived convenience file.

Human review:

- `PATCH /jobs/{job_id}/review` either:
  - approves as-is (`corrected_key_info: null`) and writes a `HUMAN_APPROVED` supervision event
  - saves a correction and appends `HUMAN_CORRECTED` lineage plus a new current canonical truth
- `POST /jobs/{job_id}/supervision-events` is the canonical append-only supervision API.
- Export layer:
  - raw dataset exports are created as snapshot bundles with `manifest.json` and `rows.jsonl`
  - augmented datasets can be registered separately in `dataset_versions` / `dataset_items`

### 7. Worker processing pipeline internals

Per document (in worker process):

1. Input load (`InputLoader`)
  - PDF -> images (via `pdf2image`)
  - image -> numpy array
2. Page orientation correction (`ImageProcessor`)
3. Table rotation correction (`ImageProcessor`)
4. Layout detection (`LayoutExecutor`)
  - detector backend (legacy/rapid)
  - postprocess
  - optional relabel
  - reading order
5. OCR (`OCRExecutor`)
  - crop-first batching
6. Table recognition (`TableExecutor`)
  - wired/wireless/LLM routing through `TableRecognitionManager`
7. Markdown generation (`MarkdownGenerator`)

Job-level outputs:

- combined markdown across pages
- per-page result metadata
- serialized JSON artifacts

### 8. API details that matter operationally

Submission mode:

- `POST /jobs` accepts either uploaded file or server path (`input_path`), mutually exclusive.

Result retrieval:

- `GET /jobs/{job_id}/results` available for `COMPLETED` and `COMPLETED_PARTIAL`.

Real-time updates:

- `WS /ws` broadcasts:
  - `job_created`
  - `job_status_changed`
  - `queue_stats_updated`

Webhooks:

- If `webhook_url` is supplied at submit time, completion path sends:
  - `job_id`
  - `status`
  - `output_dir`
  - `error`

### 9. Config and preset system

Config loader:

- `ConfigLoader.load_preset(name)` returns sectioned config:
  - `pipeline`
  - `layout`
  - `orientation`
  - `ocr`
  - `table`
  - `markdown`
  - `key_info`

Preset map currently includes:

- `high_quality`
- `fast`
- `balanced`
- `custom`
- `vehicle_document`
- `order_document`
- `order_document2`
- `new_vehicle_document`
- `order_document3`
- `invoice_document`

Runtime env vars read by API startup:

- `PIPELINE_PRESET`
- `PIPELINE_NUM_WORKERS`
- `PIPELINE_DB_PATH`
- `PIPELINE_QUEUE_MAXSIZE`

CLI/TUI API target env var:

- `PIPELINE_API_URL`

### 10. Extension points

Common customization points:

- Add a new preset in `configs/presets/` and register it in `ConfigLoader.PRESET_MAP`.
- Add/modify KIE template via API or TUI.
- Change queue capacity/worker counts for throughput vs latency.
- Introduce new processing stage in `pipeline/core/steps/` and wire it in `EnhancedPipeline`.
- Add new export/report scripts under `scripts/`.

### 11. Data augmentation pipeline

The project includes a self-contained data augmentation pipeline at `pipeline/data_augmentation/` that generates synthetic training data from reviewed extraction outputs. It still exposes the individual `prepare-seeds`, `block1`, `block2`, and `block3` commands, but the production entrypoint is now `run-all`, which can ingest:

- raw folders directly: `--raw-dir` + `--gt-dir`
- a reviewed export bundle directly: `--bundle-path`
- the live SQLite jobs DB directly: `--db-path`

In `run-all`, the pipeline is no longer "Block path OR LLM path". It is interleaved:

1. DB/bundle/raw input becomes augmentation seeds
2. Block 1 builds templates from the real reviewed docs
3. Block 2 hardens those templates
4. Optional LLM generation uses the same current-run seeds as few-shot examples, producing:
   - ready-to-use docs that are appended to the final dataset
   - skeleton docs that are merged with Block 2 skeletons
5. Block 3 fills all merged skeletons and preserves `skeleton_source` provenance (`block2` vs `llm_gen`) in the final `dataset.jsonl`

**Block 1 — GT Reverse Matching**: Aligns ground-truth JSON values back into OCR text using a cascade of strict (exact, whitespace, compact, date variant, numeric variant) and fuzzy matching strategies. The compact strategy collapses whitespace between characters before matching, catching OCR-fragmented values like phone numbers. Produces a template with `{{placeholder}}` tokens.

**Block 2 — Template Hardening**: Recovers missing GT placeholders, detects additional structured entities (dates, phones, emails, codes) via deterministic regex sweeps, optionally runs cloud semantic review (on obfuscated text for privacy), and rebuilds `placeholder_map.json` from the final `template_v4.md` so the template/map contract stays synchronized.

**Block 3 — Factory Generation & Filling**: Classifies placeholders into generation tiers (hardcoded, bag-of-words, code-gen, passthrough), builds reusable value factories, synthesizes/falls back for missing placeholder metadata when needed, fills templates N times, validates output, quarantines bad samples, and now persists per-doc sidecars so long live-LLM runs can resume cleanly.

#### Quick start

Recommended production path: use `run-all`.

```bash
# Option A: direct DB-backed run (recommended when your reviewed jobs are already in SQLite)
python -m pipeline.data_augmentation run-all \
  --db-path output/pipeline_jobs.db \
  --artifacts-root output/artifacts \
  --corpus logistics \
  --output-dir output/augmentation/run_all_db

# Option B: direct reviewed-bundle run
python -m pipeline.data_augmentation run-all \
  --bundle-path output/artifacts/exports/raw/<snapshot_id>/bundle.zip \
  --corpus logistics \
  --output-dir output/augmentation/run_all_bundle

# Option C: raw folder run
python -m pipeline.data_augmentation run-all \
  --raw-dir output/augmentation/seeds/raw \
  --gt-dir output/augmentation/seeds/gt \
  --corpus logistics \
  --output-dir output/augmentation/run_all_raw
```

Cost-controlled smoke that exercises the interleaved flow without enabling ready-doc generation:

```bash
python -m pipeline.data_augmentation run-all \
  --db-path output/pipeline_jobs.db \
  --artifacts-root output/artifacts \
  --corpus reviewdb \
  --document-id <document_id> \
  --ready-similar 0 \
  --ready-novel 0 \
  --skeleton-similar 1 \
  --skeleton-novel 1 \
  --max-few-shot 1 \
  --samples-per-skeleton 34 \
  --output-dir output/review_smoke/live_1doc_100x
```

Important notes:

- `run-all` auto-prepares seeds internally when using `--db-path` or `--bundle-path`; a manual `prepare-seeds` step is no longer required for the normal production path.
- If `--source-data-dir` is omitted, `run-all` auto-builds `output_dir/llm_source/<corpus>/` from the current run. This is what the LLM path uses for few-shot examples, so it no longer falls back to `experiments/data_augmentation/datasets/source`.
- `--no-llm-gen` disables the LLM generation branch only. `--no-llm` disables all LLM calls pipeline-wide.
- Set any mode count to `0` to disable that mode. The four knobs are `--ready-similar`, `--ready-novel`, `--skeleton-similar`, and `--skeleton-novel`.
- `--no-llm` is still useful for fast structural validation, but it is not a quality test because bag-of-words and code-gen placeholders fall back to canonical seed values.
- The live Block 3 path supports `--resume-run-dir`, bag-of-words retry/backoff, per-doc `result.json` sidecars, and `run_state.json` progress tracking.
- Final dataset rows now preserve `_meta.skeleton_source` instead of inferring it from directory names.

#### Manual modular flow

The individual commands still work for debugging or custom workflows:

```bash
# Prepare seeds from a reviewed raw-export bundle
python -m pipeline.data_augmentation prepare-seeds \
  --bundle-path output/artifacts/exports/raw/<snapshot_id>/bundle.zip \
  --output-dir output/augmentation/seeds \
  --corpus logistics

# Block 1
python -m pipeline.data_augmentation block1 \
  --raw-dir output/augmentation/seeds/raw \
  --gt-dir output/augmentation/seeds/gt \
  --corpus logistics \
  --output-dir output/augmentation/block1

# Block 2
python -m pipeline.data_augmentation block2 \
  --block1-results output/augmentation/block1/block1_results.json

# Block 3
python -m pipeline.data_augmentation block3 \
  --block2-run-dir output/augmentation/block2/block2_<timestamp> \
  --samples-per-skeleton 10
```

#### WS2 fixed-subset experiment loop

Use the checked-in manifest and variant files to run issue-driven A/B tests on a fixed subset instead of burning time on the full 100+ doc corpora during iteration.

```bash
python experiments/data_augmentation/run_ws2_experiments.py \
  --manifest experiments/data_augmentation/ws2_subset_manifest.json \
  --variant-file experiments/data_augmentation/ws2_variants.example.json \
  --output-dir output/ws2_live
```

What this does:

- reuses the same fixed subset for `order`, `invoice`, and `vehicle`
- runs one or more named variants through Block 1 -> Block 2 -> Block 3
- writes per-variant `summary.json` and `report.md`
- writes cross-variant `comparison.json` and `comparison.md`
- measures VEHICLE template drift against the reference templates listed in the manifest

Current checked-in experiment assets:

- `experiments/data_augmentation/ws2_subset_manifest.json`
- `experiments/data_augmentation/ws2_variants.example.json`
- `experiments/data_augmentation/ws2_variants.baseline_s5.json`
- `experiments/data_augmentation/ws2_variants.default.json` (legacy single-variant baseline kept for reference)
- `experiments/data_augmentation/ws2_variants.final_s10.json`
- `experiments/data_augmentation/ws2_variants.phase1_f11_ab.json`
- `experiments/data_augmentation/ws2_variants.phase2_all.json`
- `experiments/data_augmentation/ws2_variants.scale10.json`
- `experiments/data_augmentation/run_ws2_experiments.py`

As of 2026-04-10, the fixed-subset WS2 tooling is stable for issue-driven A/B runs and the public Block 3 entrypoints now preserve the dataclass realism defaults (`render_surface_forms=True`, `per_occurrence_variation=True`) unless you override them explicitly. WS2.7 generation is also integrated into the production augmentation pipeline: the experiment is at 90% parse with 0% placeholder contamination after the 2026-04-09 fix, and the 2026-04-10 production smoke validated direct DB-backed interleaving with preserved provenance. The branch is close, but WS2 is not fully closed yet: VEHICLE alignment (WS2.1) still needs Block 2/reference-template work, WS2.3 still lacks downstream robustness validation, WS2.6 still has a remaining heuristic item, and WS2.7 still needs ready-mode text/GT validation and downstream extraction benchmarks.

#### Environment variables

LLM credentials and model routing are configured via `.env` (see `.env.example`):

| Variable | Default | Purpose |
|---|---|---|
| `LLM_API_URL` | `https://lightning.ai/api/v1/chat/completions` | Chat completions endpoint |
| `LLM_AUTH_TOKEN` | (required) | Bearer token |
| `LLM_LOCAL_MODEL` | `lightning-ai/gpt-oss-20b` | Cheap/fast model for triage + bag-of-words |
| `LLM_CLOUD_MODEL` | `google/gemini-3-flash-preview` | Cloud semantic review model |
| `LLM_PRO_MODEL` | `google/gemini-3.1-pro-preview` | Code generation model |

#### Output structure

```
output/augmentation/
  run_all_db/                    # or run_all_bundle / run_all_raw
    prepared_seeds/
      raw/
      gt/
      seed_manifest.json
    block1/
      block1_results.json
      summary.json
    block2/
      block2_<timestamp>/
        run_manifest.json
        summary.json
        <corpus>/<doc_id>/
          template_v4.md
          placeholder_map.json
    llm_source/
      <corpus>/
        <doc_id>.md              # hardened template-derived source for skeleton few-shot
        <doc_id>_og.md           # original markdown for ready-mode few-shot
        <doc_id>.json            # GT JSON
    llm_gen/
      llm_gen_<timestamp>/
        run_manifest.json
        trials/
        skeletons/
    merged_skeletons/
      <corpus>/<doc_id>/         # block2 skeleton
      <corpus>/<doc_id>_llm_gen/ # llm_gen skeleton with preserved provenance
    block3/
      block3_<timestamp>/
        run_manifest.json
        run_state.json
        summary.json
        dataset.jsonl            # aggregated training rows
        <corpus>/<doc_id>_<source>/
          result.json
          factories.json
          samples.jsonl
          sample_N_filled.md
          sample_N_gt.json
```

Block 3 output (`dataset.jsonl`) is emitted as a filesystem artifact. The current API exposes
read/download endpoints for already-registered augmented datasets (`GET /datasets/augmented*`),
but there is no public `POST /datasets/augmented` route in the live API surface.

Live validation on 2026-04-10:

- direct DB-backed `run-all --no-llm --no-llm-gen` over 5 eligible jobs produced 10 final rows
- direct DB-backed 1-doc interleaved smoke with ready modes off produced 102 final rows
- source split for that smoke: 34 `block2`, 68 `llm_gen`
- template split for that smoke: 34 from the real Block 2 skeleton, 34 from `mode2_similar_skeleton_d0`, 34 from `mode4_novel_skeleton_d0`
- the few-shot source used by the LLM branch came from `output/review_smoke/live_1doc_100x_fixed/llm_source/`, not the old experimental dataset folder

#### Architecture note

The data augmentation pipeline is fully self-contained under `pipeline/data_augmentation/` and does not affect the main pipeline API, CLI, or TUI at runtime. It has its own CLI entry points, contracts, and LLM client. It can read reviewed seeds from raw folders, reviewed export bundles, or the live SQLite DB, but it still runs offline as a separate augmentation workflow. The only API-surface integration point is the augmented dataset registration/read endpoints.

### 12. Additional project docs

- `plans/STATE_2026_04_06.md`: current project state, reviewed-lineage augmentation status, and known gaps.
- `plans/ROADMAP.md`: active backlog and next execution order (kept in sync with the consolidated state).
- `docs/API_SPECIFICATION.md`: detailed endpoint contract and examples.
- `docs/websocket_contract.md`: WS event payloads.
- `docs/UNIFIED_ARCHITECTURE.md`: architecture rationale and design decisions.
- `docs/contracts/`: versioned JSON Schema contracts for cross-repo integration.
- `docs/guides/`: Docker and MLOps educational guides.
