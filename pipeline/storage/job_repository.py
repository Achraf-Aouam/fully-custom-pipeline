from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from pipeline.storage.models import InitialOutcomeBucket, Job, JobStatus, SupervisionState
from pipeline.storage.utils import (
    dumps_json,
    guess_mime_type,
    loads_json,
    new_id,
    path_to_storage_uri,
    sha256_bytes,
    sha256_file,
    utc_now_iso,
)


class JobRepository:
    def create_job(
        self,
        input_path: str,
        output_dir: str,
        source: str = "api",
        kie_config: Optional[Dict[str, Any]] = None,
        webhook_url: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        job_id = new_id()
        document_id = new_id()
        source_artifact_id = new_id()
        now = utc_now_iso()
        input_file = Path(input_path).resolve()
        ingest_source = (
            "upload" if "input\\uploads" in str(input_file).lower() else "server_path"
        )
        source_exists = input_file.exists() and input_file.is_file()
        source_sha = (
            sha256_file(input_file)
            if source_exists
            else sha256_bytes(str(input_file).encode("utf-8"))
        )
        source_mime = guess_mime_type(input_file)
        meta_json = metadata or {}

        with self._get_conn() as conn:
            conn.execute(
                """
                INSERT INTO artifacts(
                    id, artifact_role, artifact_format, mime_type, storage_uri,
                    sha256, size_bytes, producer_run_id, metadata_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source_artifact_id,
                    "SOURCE_FILE",
                    input_file.suffix.lstrip(".") or "bin",
                    source_mime,
                    path_to_storage_uri(input_file),
                    source_sha,
                    input_file.stat().st_size if source_exists else None,
                    job_id,
                    dumps_json(
                        {
                            "job_id": job_id,
                            "document_id": document_id,
                            "file_name": input_file.name,
                        }
                    ),
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO documents(
                    id, latest_job_id, source_artifact_id, source_file_name, source_media_type,
                    source_sha256, ingest_source, ingest_metadata_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    job_id,
                    source_artifact_id,
                    input_file.name,
                    source_mime,
                    source_sha,
                    ingest_source,
                    dumps_json(meta_json),
                    now,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO jobs(
                    id, document_id, latest_extraction_run_id, input_path, output_dir,
                    status, source, created_at, kie_enabled, kie_config, webhook_url,
                    metadata
                )
                VALUES (?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    document_id,
                    str(input_file),
                    str(Path(output_dir).resolve()),
                    JobStatus.PENDING.value,
                    source,
                    now,
                    1 if kie_config else 0,
                    dumps_json(kie_config),
                    webhook_url,
                    dumps_json(meta_json),
                ),
            )
        return job_id

    def update_status(
        self,
        job_id: str,
        status: JobStatus,
        error: Optional[str] = None,
        result_summary: Optional[Dict[str, Any]] = None,
    ) -> None:
        now = utc_now_iso()
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT started_at FROM jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
            if not row:
                return

            updates: Dict[str, Any] = {"status": status.value}
            if status == JobStatus.PROCESSING and not row["started_at"]:
                updates["started_at"] = now

            terminal_statuses = {
                JobStatus.COMPLETED,
                JobStatus.COMPLETED_PARTIAL,
                JobStatus.FAILED,
                JobStatus.INTERRUPTED,
                JobStatus.TIMED_OUT,
            }
            if status in terminal_statuses:
                updates["completed_at"] = now
                if row["started_at"]:
                    updates["duration_seconds"] = conn.execute(
                        "SELECT (julianday(?) - julianday(?)) * 86400",
                        (now, row["started_at"]),
                    ).fetchone()[0]
            if error is not None:
                updates["error"] = error
            if result_summary is not None:
                updates["result_summary"] = dumps_json(result_summary)

            set_clause = ", ".join(f"{key} = ?" for key in updates)
            conn.execute(
                f"UPDATE jobs SET {set_clause} WHERE id = ?",
                [*updates.values(), job_id],
            )

    def get_job(self, job_id: str) -> Optional[Job]:
        with self._get_conn() as conn:
            row = conn.execute(self._job_query(where_clause="WHERE j.id = ?"), (job_id,)).fetchone()
        return self._row_to_job(row) if row else None

    def list_jobs(
        self,
        status: Optional[JobStatus] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[Job]:
        params: List[Any] = []
        where = ""
        if status:
            where = "WHERE j.status = ?"
            params.append(status.value)
        params.extend([limit, offset])
        query = self._job_query(where_clause=where)
        query += " ORDER BY j.created_at DESC LIMIT ? OFFSET ?"
        with self._get_conn() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_job(row) for row in rows]

    def get_pending_jobs(self) -> List[Job]:
        query = self._job_query(where_clause="WHERE j.status = 'PENDING'")
        query += " ORDER BY j.created_at ASC"
        with self._get_conn() as conn:
            rows = conn.execute(query).fetchall()
        return [self._row_to_job(row) for row in rows]

    def get_queue_position(self, job_id: str) -> Optional[int]:
        with self._get_conn() as conn:
            target = conn.execute(
                "SELECT created_at, status FROM jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
            if not target or target["status"] != JobStatus.PENDING.value:
                return None
            row = conn.execute(
                """
                SELECT 1 + COUNT(*) AS queue_position
                FROM jobs older
                WHERE older.status = 'PENDING'
                  AND (
                    older.created_at < ?
                    OR (older.created_at = ? AND older.id < ?)
                  )
                """,
                (target["created_at"], target["created_at"], job_id),
            ).fetchone()
        return row["queue_position"]

    def queue_stats(self) -> Dict[str, Any]:
        counts = {f"{status.value.lower()}_count": 0 for status in JobStatus}
        with self._get_conn() as conn:
            for row in conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM jobs GROUP BY status"
            ).fetchall():
                counts[f"{row['status'].lower()}_count"] = row["cnt"]
            avg_row = conn.execute(
                """
                SELECT AVG(duration_seconds) AS avg_duration
                FROM jobs
                WHERE status = 'COMPLETED' AND duration_seconds IS NOT NULL
                """
            ).fetchone()
        counts["avg_processing_time"] = avg_row["avg_duration"] if avg_row else None
        return counts

    def detect_stale_jobs(self, max_age_seconds: float = 3600.0) -> List[str]:
        with self._get_conn() as conn:
            rows = conn.execute(
                """
                SELECT id
                FROM jobs
                WHERE status IN ('PROCESSING', 'KIE_RUNNING')
                  AND started_at IS NOT NULL
                  AND (julianday('now') - julianday(started_at)) * 86400 > ?
                """,
                (max_age_seconds,),
            ).fetchall()
        return [row["id"] for row in rows]

    def _job_query(self, where_clause: str = "") -> str:
        return f"""
            WITH latest_events AS (
                SELECT document_id, id, applied_state, created_at
                FROM supervision_events
                WHERE id IN (
                    SELECT id
                    FROM (
                        SELECT id,
                               ROW_NUMBER() OVER (
                                   PARTITION BY document_id
                                   ORDER BY created_at DESC, id DESC
                               ) AS rn
                        FROM supervision_events
                    )
                    WHERE rn = 1
                )
            ),
            first_events AS (
                SELECT document_id, applied_state
                FROM supervision_events
                WHERE id IN (
                    SELECT id
                    FROM (
                        SELECT id,
                               ROW_NUMBER() OVER (
                                   PARTITION BY document_id
                                   ORDER BY created_at ASC, id ASC
                               ) AS rn
                        FROM supervision_events
                    )
                    WHERE rn = 1
                )
            )
            SELECT
                j.*,
                er.confidence_score AS latest_confidence,
                COALESCE(le.applied_state, 'UNREVIEWED') AS current_supervision_state,
                CASE
                    WHEN fe.applied_state IS NULL THEN 'UNKNOWN'
                    WHEN fe.applied_state IN ('XGBOOST_APPROVED', 'HUMAN_APPROVED') THEN 'INITIALLY_CORRECT'
                    ELSE 'INITIALLY_WRONG'
                END AS initial_outcome_bucket,
                CASE
                    WHEN COALESCE(le.applied_state, 'UNREVIEWED') IN (
                        'XGBOOST_APPROVED', 'HUMAN_APPROVED',
                        'HUMAN_CORRECTED', 'LLM_CORRECTED'
                    ) THEN 1
                    ELSE 0
                END AS augmentation_eligible
            FROM jobs j
            LEFT JOIN extraction_runs er ON er.id = j.latest_extraction_run_id
            LEFT JOIN latest_events le ON le.document_id = j.document_id
            LEFT JOIN first_events fe ON fe.document_id = j.document_id
            {where_clause}
        """

    def _row_to_job(self, row) -> Job:
        return Job(
            id=row["id"],
            document_id=row["document_id"],
            latest_extraction_run_id=row["latest_extraction_run_id"],
            input_path=row["input_path"],
            output_dir=row["output_dir"],
            status=JobStatus(row["status"]),
            source=row["source"],
            created_at=row["created_at"],
            started_at=row["started_at"],
            completed_at=row["completed_at"],
            duration_seconds=row["duration_seconds"],
            error=row["error"],
            kie_enabled=bool(row["kie_enabled"]),
            kie_config=loads_json(row["kie_config"]),
            webhook_url=row["webhook_url"],
            metadata=loads_json(row["metadata"]),
            result_summary=loads_json(row["result_summary"]),
            confidence=row["latest_confidence"],
            current_supervision_state=SupervisionState(row["current_supervision_state"]),
            initial_outcome_bucket=InitialOutcomeBucket(row["initial_outcome_bucket"]),
            augmentation_eligible=bool(row["augmentation_eligible"]),
        )
