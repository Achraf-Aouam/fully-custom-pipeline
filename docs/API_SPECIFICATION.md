# Document Pipeline API Specification

> **Document status:** `live spec`
> **Last verified against code:** `2026-04-06`
> **Implementation source:** [`pipeline/api/main.py`](../pipeline/api/main.py)
> **Machine-readable contracts:** [`docs/contracts`](./contracts)
> **Current state summary:** [`plans/STATE_2026_04_06.md`](../plans/STATE_2026_04_06.md)

This document describes the API surface that is implemented today.

## Status Convention

This repo now uses the following document-status labels at the top of docs and plans:

- `live spec`: current contract readers should implement against
- `implemented design`: historical design that largely matches shipped behavior
- `archived rationale`: kept for audit/history, not the active contract
- `backlog ideas`: useful recommendations, not committed scope
- `future guide`: forward-looking operational guidance, not proof of implementation
- `superseded / partially completed`: older plan with some work shipped and some replaced

## Base URL And Runtime

| Environment | Base URL |
| --- | --- |
| Development | `http://localhost:8000` |
| Production | configurable |

The API server is started through `run_api.py` / `pipeline server start` and reads:

- `PIPELINE_PRESET`
- `PIPELINE_NUM_WORKERS`
- `PIPELINE_DB_PATH`
- `PIPELINE_QUEUE_MAXSIZE`

## Current Behavior Summary

- The canonical storage model is lineage-first and artifact-backed.
- The job API remains the main client surface for CLI/TUI usage.
- KIE is now explicitly opt-in.
- `kie_template` resolution is DB-first with built-in preset fallback, so preset-backed
  job submission works on a clean DB.
- `PATCH /jobs/{job_id}/review` is a compatibility wrapper over append-only supervision events.
- Dataset/admin endpoints are live.

## Authentication

Current implementation: none.

## Endpoint Summary

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | alias of health |
| `GET` | `/health` | server + worker health |
| `POST` | `/jobs` | submit a job |
| `GET` | `/jobs` | list jobs |
| `GET` | `/jobs/{job_id}` | job status |
| `GET` | `/jobs/{job_id}/results` | job results |
| `GET` | `/jobs/{job_id}/download/{filename}` | download derived output file |
| `GET` | `/jobs/{job_id}/source-file` | download original source file |
| `GET` | `/jobs/pending-review` | list unreviewed extraction-bearing jobs |
| `PATCH` | `/jobs/{job_id}/review` | compatibility human review endpoint |
| `POST` | `/jobs/{job_id}/supervision-events` | canonical append-only supervision write |
| `GET` | `/queue/stats` | queue counts |
| `GET` | `/admin/datasets/status` | admin readiness and lineage counts |
| `POST` | `/datasets/raw/exports` | create raw export snapshot |
| `GET` | `/datasets/raw/exports/{id}` | raw export snapshot status |
| `GET` | `/datasets/raw/exports/{id}/download` | download raw export bundle |
| `GET` | `/datasets/augmented` | list registered augmented datasets |
| `GET` | `/datasets/augmented/{dataset_version_id}` | augmented dataset detail |
| `GET` | `/datasets/augmented/{dataset_version_id}/download` | download augmented dataset bundle |
| `GET` | `/config/presets` | list pipeline presets |
| `GET` | `/config/kie-templates` | list KIE templates |
| `GET` | `/config/kie-templates/{name}` | get KIE template |
| `POST` | `/config/kie-templates` | save KIE template |
| `DELETE` | `/config/kie-templates/{name}` | delete KIE template |
| `WS` | `/ws` | realtime events |

## Health And Queue

### `GET /health`

Returns:

```json
{
  "status": "healthy",
  "workers": {
    "alive": 1,
    "total": 1,
    "dead_workers": []
  },
  "queue_stats": {
    "pending_count": 0,
    "processing_count": 0,
    "kie_running_count": 0,
    "completed_count": 2,
    "completed_partial_count": 0,
    "failed_count": 0,
    "interrupted_count": 0,
    "timed_out_count": 0,
    "avg_processing_time": 5.2
  }
}
```

### `GET /queue/stats`

Adds queue-capacity fields on top of the store counts:

```json
{
  "pending_count": 0,
  "processing_count": 0,
  "kie_running_count": 0,
  "completed_count": 2,
  "completed_partial_count": 0,
  "failed_count": 0,
  "interrupted_count": 0,
  "timed_out_count": 0,
  "avg_processing_time": 5.2,
  "queue_capacity": 100,
  "queue_utilization": 0.0
}
```

## Job Submission And Retrieval

### `POST /jobs`

Content type: `multipart/form-data`

Accepted fields:

| Field | Type | Notes |
| --- | --- | --- |
| `file` | upload | mutually exclusive with `input_path` |
| `input_path` | string | mutually exclusive with `file` |
| `kie_template` | string | mutually exclusive with `kie_config` |
| `kie_config` | JSON string | mutually exclusive with `kie_template` |
| `run_kie` | boolean form field | if `true` and no template/config is supplied, KIE runs with global defaults |
| `webhook_url` | string | optional |
| `metadata` | JSON object string | optional |

KIE rules:

- If `kie_template` is provided, the server resolves it into an inline KIE config.
  Resolution order is:
  1. saved DB template
  2. built-in preset from `ConfigLoader.PRESET_MAP`
- If both a saved DB template and a built-in preset exist with the same name, the saved
  DB template wins and missing fields may be filled from preset defaults.
- If `kie_config` is provided, that inline config is used.
- If neither is provided and `run_kie=false`, KIE is disabled.
- If neither is provided and `run_kie=true`, KIE is enabled with global defaults.

Success response:

```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "PENDING",
  "queue_position": 1,
  "estimated_wait_seconds": 0.0
}
```

Error cases:

- `400` invalid input, invalid JSON, or invalid KIE config shape
- `404` missing `input_path` file or unknown template
- `503` queue full or pipeline unavailable

### `GET /jobs`

Query params:

- `status`
- `limit` (default `50`)
- `offset` (default `0`)

Returns a list of `JobStatusResponse`.

### `GET /jobs/{job_id}`

Returns one `JobStatusResponse`.

If the job is `PENDING`, the response also includes:

- `queue_position`
- `estimated_wait_seconds`

### `JobStatusResponse`

```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "COMPLETED",
  "file_name": "invoice.pdf",
  "input_path": "D:/input/invoice.pdf",
  "output_dir": "D:/output/jobs/550e8400-e29b-41d4-a716-446655440000",
  "source": "api",
  "created_at": "2026-04-03T08:00:00+00:00",
  "started_at": "2026-04-03T08:00:01+00:00",
  "completed_at": "2026-04-03T08:00:07+00:00",
  "duration_seconds": 6.0,
  "error": null,
  "result_summary": null,
  "kie_config": {
    "system_prompt": "Extract invoice fields"
  },
  "metadata": {
    "original_file_name": "invoice.pdf"
  },
  "confidence": 87.4,
  "document_id": "document-uuid",
  "extraction_run_id": "run-uuid",
  "current_supervision_state": "HUMAN_APPROVED",
  "initial_outcome_bucket": "INITIALLY_CORRECT",
  "augmentation_eligible": true,
  "queue_position": null,
  "estimated_wait_seconds": null
}
```

Important lineage fields:

- `document_id`
- `extraction_run_id`
- `current_supervision_state`
- `initial_outcome_bucket`
- `augmentation_eligible`

## Job Results And File Access

### `GET /jobs/{job_id}/results`

Allowed only for `COMPLETED` and `COMPLETED_PARTIAL`.

Returns:

```json
{
  "markdown": "# Parsed document",
  "key_info": {
    "invoice_number": "INV-001"
  },
  "output_files": [
    "document.md",
    "key_info.json"
  ]
}
```

Notes:

- `key_info` is the current canonical truth payload, not necessarily the original LLM output.
- `output_files` are convenience outputs under the job output directory.

### `GET /jobs/{job_id}/download/{filename}`

Downloads a file under the job output directory.

### `GET /jobs/{job_id}/source-file`

Downloads the original submitted PDF or image when still available on disk.

## Review And Supervision

### `GET /jobs/pending-review`

Returns extraction-bearing jobs that are:

- `COMPLETED` or `COMPLETED_PARTIAL`
- still `UNREVIEWED`
- already have a current canonical truth payload

Ordering:

- lowest confidence first
- jobs with missing confidence last

### `PATCH /jobs/{job_id}/review`

Compatibility wrapper for human review clients.

Request:

```json
{
  "corrected_key_info": null,
  "reviewer": "achraf"
}
```

Behavior:

- `corrected_key_info = null` writes a `HUMAN_APPROVED` supervision event
- `corrected_key_info = {...}` writes a `HUMAN_CORRECTED` supervision event
- the endpoint no longer overwrites DB review flags because review is append-only lineage
- convenience `key_info.json` is still updated on correction

Response:

```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "was_corrected": false,
  "reviewed_at": "2026-04-03T10:00:00+00:00",
  "message": "Approved as-is",
  "current_supervision_state": "HUMAN_APPROVED",
  "augmentation_eligible": true
}
```

### `POST /jobs/{job_id}/supervision-events`

Canonical write endpoint for supervision lineage.

Request:

```json
{
  "applied_state": "REJECTED",
  "actor": {
    "type": "human",
    "id": "achraf"
  },
  "correction_payload": null,
  "reason_code": "bad_doc",
  "notes": "Unreadable scan",
  "supersedes_event_id": null
}
```

Response:

```json
{
  "event_id": "event-uuid",
  "job_id": "job-uuid",
  "document_id": "document-uuid",
  "current_supervision_state": "REJECTED",
  "initial_outcome_bucket": "INITIALLY_WRONG",
  "augmentation_eligible": false,
  "created_at": "2026-04-03T10:05:00+00:00"
}
```

Validation rules:

- only completed extraction-bearing jobs are accepted
- correction states require `correction_payload`
- approval/rejection states must not carry `correction_payload`

## Dataset And Export Endpoints

### `GET /admin/datasets/status`

Returns current readiness counts and lineage state summaries.

Example:

```json
{
  "generated_at": "2026-04-03T11:00:00+00:00",
  "job_status_counts": {
    "PENDING": 0,
    "PROCESSING": 0,
    "KIE_RUNNING": 0,
    "COMPLETED": 3,
    "COMPLETED_PARTIAL": 0,
    "FAILED": 0,
    "INTERRUPTED": 0,
    "TIMED_OUT": 0
  },
  "supervision_state_counts": {
    "UNREVIEWED": 1,
    "XGBOOST_APPROVED": 0,
    "HUMAN_APPROVED": 1,
    "HUMAN_CORRECTED": 1,
    "LLM_CORRECTED": 0,
    "REJECTED": 0
  },
  "initial_outcome_bucket_counts": {
    "UNKNOWN": 1,
    "INITIALLY_CORRECT": 1,
    "INITIALLY_WRONG": 1
  },
  "dataset_readiness": {
    "completed_real_docs_with_extraction": 3,
    "raw_export_eligible_docs": 3,
    "augmentation_eligible_docs": 2
  }
}
```

### `POST /datasets/raw/exports`

Creates a raw export snapshot immediately and returns its metadata.

Request:

```json
{
  "format": "jsonl_bundle",
  "filters": {
    "completed_only": true,
    "include_unreviewed": true,
    "include_augmented": false,
    "augmentation_eligible_only": false,
    "document_ids": null,
    "created_from": null,
    "created_to": null
  },
  "created_by": "mlops-bot",
  "note": "nightly export"
}
```

Rules:

- only `jsonl_bundle` is supported
- `include_augmented` must remain `false`
- `augmentation_eligible_only=true` limits rows to the current augmentation seed states:
  `XGBOOST_APPROVED`, `HUMAN_APPROVED`, `HUMAN_CORRECTED`, `LLM_CORRECTED`

Response:

```json
{
  "snapshot_id": "snapshot-uuid",
  "export_kind": "RAW_REAL_DOCS",
  "status": "READY",
  "row_schema_version": "raw_dataset_row.v1",
  "row_count": 12,
  "filters": {
    "completed_only": true,
    "include_unreviewed": true,
    "include_augmented": false,
    "augmentation_eligible_only": false,
    "document_ids": null,
    "created_from": null,
    "created_to": null
  },
  "manifest_artifact_id": "artifact-uuid",
  "bundle_artifact_id": "artifact-uuid",
  "created_by": "mlops-bot",
  "created_at": "2026-04-03T11:10:00+00:00",
  "completed_at": "2026-04-03T11:10:00+00:00",
  "error": null
}
```

### `GET /datasets/raw/exports/{snapshot_id}`

Returns the stored snapshot metadata.

### `GET /datasets/raw/exports/{snapshot_id}/download`

Downloads the snapshot bundle.

Current bundle layout:

- `manifest.json`
- `rows.jsonl`

Errors:

- `404` snapshot missing
- `409` snapshot exists but is not ready

### `GET /datasets/augmented`

Lists registered augmented dataset versions.

Query params:

- `dataset_role`
- `limit`
- `offset`

### `GET /datasets/augmented/{dataset_version_id}`

Returns one augmented dataset summary including the bundle artifact reference.

Example:

```json
{
  "dataset_version_id": "dataset-uuid",
  "dataset_role": "AUGMENTED_TRAIN",
  "source_system": "data_augmentation",
  "source_run_id": "augment-run-001",
  "target_schema_version": "augmented_dataset_summary.v1",
  "row_count": 2,
  "quarantined_count": 1,
  "created_at": "2026-04-03T11:30:00+00:00",
  "bundle_artifact": {
    "artifact_id": "artifact-uuid",
    "storage_uri": "file:///D:/.../augmented_bundle.zip",
    "sha256": "abc123"
  }
}
```

### `GET /datasets/augmented/{dataset_version_id}/download`

Downloads the registered augmented dataset bundle.

## Presets And Templates

### `GET /config/presets`

Returns preset names from `ConfigLoader.PRESET_MAP`.

### `GET /config/kie-templates`

Returns saved DB KIE templates only.

Important:

- built-in presets are not returned here
- on a clean DB this list may be empty
- `POST /jobs` can still accept a built-in preset name through `kie_template`

### `GET /config/kie-templates/{name}`

Returns a single saved DB template or `404`.

Important:

- a built-in preset name such as `order_document2` may still return `404` here on a clean
  DB while `POST /jobs` with `kie_template=order_document2` still succeeds

### `POST /config/kie-templates`

Content type: `multipart/form-data`

Fields:

- `name`
- `description`
- `system_prompt`
- `extraction_keys` as JSON string
- `validation_rules` as JSON string
- `regex_patterns` as JSON string
- `regex_descriptions` as JSON string
- `force_prompt` as JSON string

Response:

```json
{
  "status": "saved",
  "name": "invoice_extractor"
}
```

### `DELETE /config/kie-templates/{name}`

Response:

```json
{
  "status": "deleted",
  "name": "invoice_extractor"
}
```

## WebSocket

The API exposes `WS /ws`.

The server accepts the connection, then waits for incoming text frames to keep the connection alive and detect disconnects. Clients receive broadcast JSON events.

Current event shapes are documented in [`docs/websocket_contract.md`](./websocket_contract.md).

## Core Enums

### Job Status

- `PENDING`
- `PROCESSING`
- `KIE_RUNNING`
- `COMPLETED`
- `COMPLETED_PARTIAL`
- `FAILED`
- `INTERRUPTED`
- `TIMED_OUT`

### Supervision State

- `UNREVIEWED`
- `XGBOOST_APPROVED`
- `HUMAN_APPROVED`
- `HUMAN_CORRECTED`
- `LLM_CORRECTED`
- `REJECTED`

### Initial Outcome Bucket

- `UNKNOWN`
- `INITIALLY_CORRECT`
- `INITIALLY_WRONG`

## Data Augmentation Pipeline (Offline CLI)

The data augmentation pipeline at `pipeline/data_augmentation/` is a separate offline tool that generates synthetic training data. It does **not** add or modify any API endpoints — it is invoked via CLI only.

### CLI Entry Points

```bash
# Prepare Block 1 seed folders from a raw export bundle
python -m pipeline.data_augmentation prepare-seeds --bundle-path <bundle.zip> --output-dir <path> [--corpus <name>]

# Block 1: GT reverse matching
python -m pipeline.data_augmentation block1 --raw-dir <path> --gt-dir <path> [--template-dir <path>] [--output-dir <path>]

# Block 2: Template hardening
python -m pipeline.data_augmentation block2 --block1-results <path> [--no-llm] [--disable-cloud-review]

# Block 3: Synthetic generation
python -m pipeline.data_augmentation block3 --block2-run-dir <path> [--samples-per-skeleton N] [--no-llm]
```

### Integration with API

Block 3 output (`dataset.jsonl`) feeds into the existing augmented dataset endpoints:

- `GET /datasets/augmented` — list registered augmented datasets
- `GET /datasets/augmented/{dataset_version_id}` — single dataset detail
- `GET /datasets/augmented/{dataset_version_id}/download` — download bundle

LLM configuration is read from `.env` (see `.env.example` at repo root). The augmentation pipeline has no runtime dependency on the API server.

## Client Compatibility Notes

- CLI and TUI still rely on the preserved job/template/queue/websocket endpoints.
- Endpoint additions are additive.
- The data augmentation pipeline is self-contained and does not affect any existing endpoint or client.
- The main intentional behavior change is KIE opt-in: submissions without template/config only run KIE if `run_kie=true`.
