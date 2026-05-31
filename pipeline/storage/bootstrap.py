from __future__ import annotations

import sqlite3
from pathlib import Path

from pipeline.storage.utils import utc_now_iso


SCHEMA_VERSION = "lineage_v2"


class SchemaBootstrap:
    def __init__(
        self,
        db_path: str = "output/pipeline_jobs.db",
        artifacts_root: str = "output/artifacts",
    ):
        self._db_path = str(Path(db_path).resolve())
        self._artifacts_root = str(Path(artifacts_root).resolve())
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        Path(self._artifacts_root).mkdir(parents=True, exist_ok=True)
        self._verify_schema_or_raise()
        self._init_db()

    @property
    def db_path(self) -> str:
        return self._db_path

    @property
    def artifacts_root(self) -> str:
        return self._artifacts_root

    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.row_factory = sqlite3.Row
        return conn

    def _verify_schema_or_raise(self) -> None:
        db_file = Path(self._db_path)
        if not db_file.exists():
            return

        with sqlite3.connect(self._db_path) as conn:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if not tables:
                return
            if "schema_meta" not in tables:
                raise RuntimeError(
                    "Legacy database detected at "
                    f"{self._db_path}. Delete it once and restart to bootstrap "
                    "the lineage_v2 schema."
                )

            row = conn.execute(
                "SELECT value FROM schema_meta WHERE key = 'schema_version'"
            ).fetchone()
            version = row[0] if row else None
            if version != SCHEMA_VERSION:
                raise RuntimeError(
                    f"Unsupported schema version at {self._db_path}: {version!r}. "
                    "Delete the DB once during this dev reset."
                )

    def _init_db(self) -> None:
        now = utc_now_iso()
        with self._get_conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS artifacts (
                    id TEXT PRIMARY KEY,
                    artifact_role TEXT NOT NULL,
                    artifact_format TEXT NOT NULL,
                    mime_type TEXT NOT NULL,
                    storage_uri TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    size_bytes INTEGER,
                    producer_run_id TEXT,
                    metadata_json TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    latest_job_id TEXT,
                    source_artifact_id TEXT NOT NULL,
                    source_file_name TEXT NOT NULL,
                    source_media_type TEXT NOT NULL,
                    source_sha256 TEXT NOT NULL,
                    ingest_source TEXT NOT NULL,
                    ingest_metadata_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (source_artifact_id) REFERENCES artifacts(id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    latest_extraction_run_id TEXT,
                    input_path TEXT NOT NULL,
                    output_dir TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    source TEXT NOT NULL DEFAULT 'api',
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    completed_at TEXT,
                    duration_seconds REAL,
                    error TEXT,
                    kie_enabled INTEGER NOT NULL DEFAULT 0,
                    kie_config TEXT,
                    webhook_url TEXT,
                    metadata TEXT,
                    result_summary TEXT,
                    FOREIGN KEY (document_id) REFERENCES documents(id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS extraction_runs (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    job_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version TEXT,
                    system_prompt_text TEXT,
                    full_user_prompt_text TEXT,
                    raw_llm_response_artifact_id TEXT,
                    token_logprob_artifact_id TEXT,
                    confidence_score REAL,
                    confidence_label TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    completed_at TEXT,
                    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE,
                    FOREIGN KEY (job_id) REFERENCES jobs(id) ON DELETE CASCADE,
                    FOREIGN KEY (raw_llm_response_artifact_id) REFERENCES artifacts(id),
                    FOREIGN KEY (token_logprob_artifact_id) REFERENCES artifacts(id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS extraction_outputs (
                    id TEXT PRIMARY KEY,
                    extraction_run_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    output_role TEXT NOT NULL,
                    json_payload TEXT NOT NULL,
                    payload_sha256 TEXT NOT NULL,
                    producer_event_id TEXT,
                    is_current INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (extraction_run_id) REFERENCES extraction_runs(id) ON DELETE CASCADE,
                    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS supervision_events (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    extraction_run_id TEXT NOT NULL,
                    actor_type TEXT NOT NULL,
                    actor_id TEXT,
                    applied_state TEXT NOT NULL,
                    correction_output_id TEXT,
                    reason_code TEXT,
                    notes TEXT,
                    supersedes_event_id TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE,
                    FOREIGN KEY (extraction_run_id) REFERENCES extraction_runs(id) ON DELETE CASCADE,
                    FOREIGN KEY (correction_output_id) REFERENCES extraction_outputs(id),
                    FOREIGN KEY (supersedes_event_id) REFERENCES supervision_events(id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dataset_export_snapshots (
                    id TEXT PRIMARY KEY,
                    export_kind TEXT NOT NULL,
                    status TEXT NOT NULL,
                    request_filters_json TEXT NOT NULL,
                    row_schema_version TEXT NOT NULL,
                    manifest_artifact_id TEXT,
                    bundle_artifact_id TEXT,
                    row_count INTEGER,
                    created_by TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    completed_at TEXT,
                    FOREIGN KEY (manifest_artifact_id) REFERENCES artifacts(id),
                    FOREIGN KEY (bundle_artifact_id) REFERENCES artifacts(id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dataset_versions (
                    id TEXT PRIMARY KEY,
                    dataset_role TEXT NOT NULL,
                    source_system TEXT NOT NULL,
                    source_run_id TEXT,
                    manifest_artifact_id TEXT NOT NULL,
                    bundle_artifact_id TEXT NOT NULL,
                    row_count INTEGER NOT NULL,
                    quarantined_count INTEGER DEFAULT 0,
                    target_schema_version TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (manifest_artifact_id) REFERENCES artifacts(id),
                    FOREIGN KEY (bundle_artifact_id) REFERENCES artifacts(id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dataset_items (
                    id TEXT PRIMARY KEY,
                    dataset_version_id TEXT NOT NULL,
                    source_document_id TEXT,
                    source_skeleton_id TEXT,
                    input_artifact_id TEXT NOT NULL,
                    output_artifact_id TEXT NOT NULL,
                    meta_artifact_id TEXT,
                    is_quarantined INTEGER NOT NULL DEFAULT 0,
                    quality_flags_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (dataset_version_id) REFERENCES dataset_versions(id) ON DELETE CASCADE,
                    FOREIGN KEY (source_document_id) REFERENCES documents(id),
                    FOREIGN KEY (input_artifact_id) REFERENCES artifacts(id),
                    FOREIGN KEY (output_artifact_id) REFERENCES artifacts(id),
                    FOREIGN KEY (meta_artifact_id) REFERENCES artifacts(id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pipeline_runs (
                    id TEXT PRIMARY KEY,
                    run_type TEXT NOT NULL,
                    producer TEXT NOT NULL,
                    parent_run_id TEXT,
                    status TEXT NOT NULL,
                    config_json TEXT,
                    run_manifest_artifact_id TEXT,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    completed_at TEXT,
                    FOREIGN KEY (parent_run_id) REFERENCES pipeline_runs(id),
                    FOREIGN KEY (run_manifest_artifact_id) REFERENCES artifacts(id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS step_runs (
                    id TEXT PRIMARY KEY,
                    pipeline_run_id TEXT NOT NULL,
                    step_name TEXT NOT NULL,
                    step_order INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    config_json TEXT,
                    summary_json TEXT,
                    created_at TEXT NOT NULL,
                    completed_at TEXT,
                    FOREIGN KEY (pipeline_run_id) REFERENCES pipeline_runs(id) ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS model_invocations (
                    id TEXT PRIMARY KEY,
                    step_run_id TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version TEXT,
                    prompt_version TEXT,
                    request_artifact_id TEXT,
                    response_artifact_id TEXT,
                    token_logprob_artifact_id TEXT,
                    latency_ms INTEGER,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (step_run_id) REFERENCES step_runs(id) ON DELETE CASCADE,
                    FOREIGN KEY (request_artifact_id) REFERENCES artifacts(id),
                    FOREIGN KEY (response_artifact_id) REFERENCES artifacts(id),
                    FOREIGN KEY (token_logprob_artifact_id) REFERENCES artifacts(id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kie_templates (
                    name TEXT PRIMARY KEY,
                    description TEXT,
                    system_prompt TEXT,
                    extraction_keys TEXT,
                    validation_rules TEXT,
                    regex_patterns TEXT,
                    regex_descriptions TEXT,
                    force_prompt TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_status_created_at ON jobs(status, created_at)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_document_id ON jobs(document_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_extraction_runs_job_id ON extraction_runs(job_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_extraction_runs_document_id_created_at ON extraction_runs(document_id, created_at DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_supervision_events_document_id_created_at ON supervision_events(document_id, created_at DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_dataset_export_snapshots_status ON dataset_export_snapshots(status)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_dataset_versions_role_created_at ON dataset_versions(dataset_role, created_at DESC)"
            )
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_extraction_outputs_single_current_truth
                ON extraction_outputs(document_id)
                WHERE is_current = 1 AND output_role = 'CURRENT_CANONICAL_TRUTH'
                """
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO schema_meta(key, value)
                VALUES ('schema_version', ?), ('bootstrapped_at', ?)
                """,
                (SCHEMA_VERSION, now),
            )

            interrupted_count = conn.execute(
                """
                UPDATE jobs
                SET status = 'INTERRUPTED',
                    error = 'Server restarted while job was in progress',
                    completed_at = ?
                WHERE status IN ('PROCESSING', 'KIE_RUNNING')
                """,
                (now,),
            ).rowcount
            if interrupted_count:
                conn.execute(
                    """
                    UPDATE jobs
                    SET duration_seconds = CASE
                        WHEN started_at IS NOT NULL THEN
                            (julianday(completed_at) - julianday(started_at)) * 86400
                        ELSE duration_seconds
                    END
                    WHERE status = 'INTERRUPTED' AND duration_seconds IS NULL
                    """
                )
