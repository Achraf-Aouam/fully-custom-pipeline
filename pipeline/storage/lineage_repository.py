from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from pipeline.storage.models import (
    ExtractionRunStatus,
    InitialOutcomeBucket,
    OutputRole,
    SupervisionState,
)
from pipeline.storage.utils import (
    dumps_json,
    loads_json,
    new_id,
    path_to_storage_uri,
    sha256_bytes,
    sha256_file,
    sha256_json,
    storage_uri_to_path,
    utc_now_iso,
)


class LineageRepository:
    def register_markdown_artifact(self, job_id: str, markdown_path: str) -> Optional[str]:
        markdown_file = Path(markdown_path)
        if not markdown_file.exists():
            return None

        artifact_id = new_id()
        now = utc_now_iso()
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
                    artifact_id,
                    "DOCUMENT_MARKDOWN",
                    "markdown",
                    "text/markdown",
                    path_to_storage_uri(markdown_file),
                    sha256_file(markdown_file),
                    markdown_file.stat().st_size,
                    job_id,
                    dumps_json({"job_id": job_id}),
                    now,
                ),
            )
        return artifact_id

    def register_extraction_success(
        self,
        job_id: str,
        kie_result: Any,
        kie_config: Optional[Dict[str, Any]],
    ) -> str:
        now = utc_now_iso()
        run_id = new_id()
        raw_response_artifact_id = None
        token_logprob_artifact_id = None

        with self._get_conn() as conn:
            job_row = conn.execute(
                "SELECT document_id FROM jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
            if not job_row:
                raise ValueError(f"Job not found: {job_id}")
            document_id = job_row["document_id"]
            config_dict = kie_config or {}

            raw_response = getattr(kie_result, "raw_llm_response", None)
            if raw_response is not None:
                raw_path = Path(self.artifacts_root) / f"{run_id}_raw_llm_response.json"
                raw_path.parent.mkdir(parents=True, exist_ok=True)
                raw_bytes = json.dumps(raw_response, ensure_ascii=False, indent=2).encode("utf-8")
                raw_path.write_bytes(raw_bytes)
                raw_response_artifact_id = new_id()
                conn.execute(
                    """
                    INSERT INTO artifacts(
                        id, artifact_role, artifact_format, mime_type, storage_uri,
                        sha256, size_bytes, producer_run_id, metadata_json, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        raw_response_artifact_id,
                        "RAW_LLM_RESPONSE",
                        "json",
                        "application/json",
                        path_to_storage_uri(raw_path),
                        sha256_bytes(raw_bytes),
                        len(raw_bytes),
                        run_id,
                        dumps_json({"job_id": job_id, "document_id": document_id}),
                        now,
                    ),
                )

                token_logprobs = None
                choices = raw_response.get("choices") if isinstance(raw_response, dict) else None
                if choices and isinstance(choices, list):
                    first_choice = choices[0] if choices else {}
                    if isinstance(first_choice, dict):
                        token_logprobs = first_choice.get("logprobs")
                if token_logprobs is not None:
                    logprobs_path = Path(self.artifacts_root) / f"{run_id}_token_logprobs.json"
                    logprobs_bytes = json.dumps(token_logprobs, ensure_ascii=False, indent=2).encode("utf-8")
                    logprobs_path.write_bytes(logprobs_bytes)
                    token_logprob_artifact_id = new_id()
                    conn.execute(
                        """
                        INSERT INTO artifacts(
                            id, artifact_role, artifact_format, mime_type, storage_uri,
                            sha256, size_bytes, producer_run_id, metadata_json, created_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            token_logprob_artifact_id,
                            "TOKEN_LOGPROBS",
                            "json",
                            "application/json",
                            path_to_storage_uri(logprobs_path),
                            sha256_bytes(logprobs_bytes),
                            len(logprobs_bytes),
                            run_id,
                            dumps_json({"job_id": job_id, "document_id": document_id}),
                            now,
                        ),
                    )

            conn.execute(
                """
                INSERT INTO extraction_runs(
                    id, document_id, job_id, status, provider, model_name, model_version,
                    system_prompt_text, full_user_prompt_text, raw_llm_response_artifact_id,
                    token_logprob_artifact_id, confidence_score, confidence_label, error,
                    created_at, completed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
                """,
                (
                    run_id,
                    document_id,
                    job_id,
                    ExtractionRunStatus.SUCCEEDED.value,
                    config_dict.get("llm_provider") or "llamacpp",
                    config_dict.get("key_info_llm_model") or "unknown",
                    config_dict.get("model_version"),
                    getattr(kie_result, "system_prompt", None),
                    getattr(kie_result, "full_user_prompt", None),
                    raw_response_artifact_id,
                    token_logprob_artifact_id,
                    getattr(kie_result, "confidence_score", None),
                    getattr(kie_result, "confidence_label", None),
                    now,
                    now,
                ),
            )

            original_output_id = new_id()
            current_truth_id = new_id()
            payload = getattr(kie_result, "key_info", None) or {}
            payload_json = dumps_json(payload)
            payload_sha = sha256_json(payload)
            conn.execute(
                """
                INSERT INTO extraction_outputs(
                    id, extraction_run_id, document_id, output_role, json_payload,
                    payload_sha256, producer_event_id, is_current, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, NULL, 0, ?)
                """,
                (
                    original_output_id,
                    run_id,
                    document_id,
                    OutputRole.ORIGINAL_LLM_OUTPUT.value,
                    payload_json,
                    payload_sha,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO extraction_outputs(
                    id, extraction_run_id, document_id, output_role, json_payload,
                    payload_sha256, producer_event_id, is_current, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, NULL, 1, ?)
                """,
                (
                    current_truth_id,
                    run_id,
                    document_id,
                    OutputRole.CURRENT_CANONICAL_TRUTH.value,
                    payload_json,
                    payload_sha,
                    now,
                ),
            )
            conn.execute(
                "UPDATE jobs SET latest_extraction_run_id = ? WHERE id = ?",
                (run_id, job_id),
            )

            if getattr(kie_result, "confidence_label", None) == "correct":
                event_id = new_id()
                conn.execute(
                    """
                    INSERT INTO supervision_events(
                        id, document_id, extraction_run_id, actor_type, actor_id,
                        applied_state, correction_output_id, reason_code, notes,
                        supersedes_event_id, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event_id,
                        document_id,
                        run_id,
                        "XGBOOST",
                        None,
                        SupervisionState.XGBOOST_APPROVED.value,
                        None,
                        None,
                        None,
                        None,
                        now,
                    ),
                )
        return run_id

    def register_extraction_failure(
        self,
        job_id: str,
        kie_config: Optional[Dict[str, Any]],
        error: str,
    ) -> Optional[str]:
        now = utc_now_iso()
        run_id = new_id()
        with self._get_conn() as conn:
            job_row = conn.execute(
                "SELECT document_id FROM jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
            if not job_row:
                return None
            document_id = job_row["document_id"]
            config_dict = kie_config or {}
            conn.execute(
                """
                INSERT INTO extraction_runs(
                    id, document_id, job_id, status, provider, model_name, model_version,
                    system_prompt_text, full_user_prompt_text, raw_llm_response_artifact_id,
                    token_logprob_artifact_id, confidence_score, confidence_label, error,
                    created_at, completed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, NULL, ?, ?, ?)
                """,
                (
                    run_id,
                    document_id,
                    job_id,
                    ExtractionRunStatus.FAILED.value,
                    config_dict.get("llm_provider") or "llamacpp",
                    config_dict.get("key_info_llm_model") or "unknown",
                    config_dict.get("model_version"),
                    config_dict.get("system_prompt"),
                    error,
                    now,
                    now,
                ),
            )
            conn.execute(
                "UPDATE jobs SET latest_extraction_run_id = ? WHERE id = ?",
                (run_id, job_id),
            )
        return run_id

    def create_supervision_event(
        self,
        job_id: str,
        applied_state: SupervisionState,
        actor_type: str,
        actor_id: Optional[str] = None,
        correction_payload: Optional[Dict[str, Any]] = None,
        reason_code: Optional[str] = None,
        notes: Optional[str] = None,
        supersedes_event_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        now = utc_now_iso()
        with self._get_conn() as conn:
            job = conn.execute(
                "SELECT id, document_id, latest_extraction_run_id, output_dir FROM jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
            if not job:
                raise ValueError("Job not found")
            extraction_run_id = job["latest_extraction_run_id"]
            if not extraction_run_id:
                raise ValueError("Job has no extraction run")

            if applied_state in (
                SupervisionState.HUMAN_CORRECTED,
                SupervisionState.LLM_CORRECTED,
            ) and correction_payload is None:
                raise ValueError("Correction payload is required for correction states")
            if applied_state in (
                SupervisionState.HUMAN_APPROVED,
                SupervisionState.XGBOOST_APPROVED,
                SupervisionState.REJECTED,
            ) and correction_payload is not None:
                raise ValueError("Correction payload is only valid for correction states")

            correction_output_id = None
            if correction_payload is not None:
                conn.execute(
                    """
                    UPDATE extraction_outputs
                    SET is_current = 0
                    WHERE document_id = ? AND output_role = 'CURRENT_CANONICAL_TRUTH'
                    """,
                    (job["document_id"],),
                )
                correction_output_id = new_id()
                role = (
                    OutputRole.HUMAN_CORRECTION
                    if applied_state == SupervisionState.HUMAN_CORRECTED
                    else OutputRole.LLM_CORRECTION
                )
                payload_json = dumps_json(correction_payload)
                payload_sha = sha256_json(correction_payload)
                conn.execute(
                    """
                    INSERT INTO extraction_outputs(
                        id, extraction_run_id, document_id, output_role, json_payload,
                        payload_sha256, producer_event_id, is_current, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, NULL, 0, ?)
                    """,
                    (
                        correction_output_id,
                        extraction_run_id,
                        job["document_id"],
                        role.value,
                        payload_json,
                        payload_sha,
                        now,
                    ),
                )
                current_truth_id = new_id()
                conn.execute(
                    """
                    INSERT INTO extraction_outputs(
                        id, extraction_run_id, document_id, output_role, json_payload,
                        payload_sha256, producer_event_id, is_current, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, NULL, 1, ?)
                    """,
                    (
                        current_truth_id,
                        extraction_run_id,
                        job["document_id"],
                        OutputRole.CURRENT_CANONICAL_TRUTH.value,
                        payload_json,
                        payload_sha,
                        now,
                    ),
                )

            event_id = new_id()
            conn.execute(
                """
                INSERT INTO supervision_events(
                    id, document_id, extraction_run_id, actor_type, actor_id,
                    applied_state, correction_output_id, reason_code, notes,
                    supersedes_event_id, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    job["document_id"],
                    extraction_run_id,
                    actor_type,
                    actor_id,
                    applied_state.value,
                    correction_output_id,
                    reason_code,
                    notes,
                    supersedes_event_id,
                    now,
                ),
            )
            if correction_output_id is not None:
                conn.execute(
                    "UPDATE extraction_outputs SET producer_event_id = ? WHERE id = ?",
                    (event_id, correction_output_id),
                )
                conn.execute(
                    """
                    UPDATE extraction_outputs
                    SET producer_event_id = ?
                    WHERE document_id = ? AND output_role = 'CURRENT_CANONICAL_TRUTH' AND is_current = 1
                    """,
                    (event_id, job["document_id"]),
                )

        key_info = self.get_current_canonical_truth(job_id)
        output_dir = Path(job["output_dir"])
        if key_info is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "key_info.json").write_text(
                json.dumps(key_info, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

        return {
            "event_id": event_id,
            "job_id": job_id,
            "document_id": job["document_id"],
            "current_supervision_state": applied_state.value,
            "initial_outcome_bucket": self.get_initial_outcome_bucket(job_id).value,
            "augmentation_eligible": self.is_augmentation_eligible(job_id),
            "created_at": now,
        }

    def get_initial_outcome_bucket(self, job_id: str) -> InitialOutcomeBucket:
        job = self.get_job(job_id)
        if not job:
            return InitialOutcomeBucket.UNKNOWN
        return job.initial_outcome_bucket

    def is_augmentation_eligible(self, job_id: str) -> bool:
        job = self.get_job(job_id)
        if not job:
            return False
        return job.augmentation_eligible

    def get_current_canonical_truth(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._get_conn() as conn:
            row = conn.execute(
                """
                SELECT eo.json_payload
                FROM jobs j
                JOIN extraction_outputs eo
                  ON eo.document_id = j.document_id
                WHERE j.id = ?
                  AND eo.output_role = 'CURRENT_CANONICAL_TRUTH'
                  AND eo.is_current = 1
                ORDER BY eo.created_at DESC
                LIMIT 1
                """,
                (job_id,),
            ).fetchone()
        return loads_json(row["json_payload"]) if row else None

    def get_job_results_payload(self, job_id: str) -> Dict[str, Any]:
        markdown = None
        key_info = self.get_current_canonical_truth(job_id)
        output_files = []
        with self._get_conn() as conn:
            job = conn.execute(
                "SELECT output_dir FROM jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
            if job:
                md_row = conn.execute(
                    """
                    SELECT storage_uri
                    FROM artifacts
                    WHERE artifact_role = 'DOCUMENT_MARKDOWN'
                      AND producer_run_id = ?
                    ORDER BY created_at DESC
                    LIMIT 1
                    """,
                    (job_id,),
                ).fetchone()
                if md_row:
                    markdown_path = storage_uri_to_path(md_row["storage_uri"])
                    if markdown_path.exists():
                        markdown = markdown_path.read_text(encoding="utf-8")
                output_dir = Path(job["output_dir"])
                if output_dir.exists():
                    output_files = [
                        str(path.relative_to(output_dir))
                        for path in output_dir.rglob("*")
                        if path.is_file()
                    ]
        return {
            "markdown": markdown,
            "key_info": key_info,
            "output_files": output_files,
        }

    def list_pending_review(self, limit: int = 50, offset: int = 0):
        query = self._job_query(
            where_clause="""
                WHERE j.status IN ('COMPLETED', 'COMPLETED_PARTIAL')
                  AND j.latest_extraction_run_id IS NOT NULL
                  AND EXISTS (
                      SELECT 1
                      FROM extraction_outputs eo
                      WHERE eo.document_id = j.document_id
                        AND eo.output_role = 'CURRENT_CANONICAL_TRUTH'
                        AND eo.is_current = 1
                  )
                  AND COALESCE(le.applied_state, 'UNREVIEWED') = 'UNREVIEWED'
            """
        )
        query += """
            ORDER BY
                CASE WHEN er.confidence_score IS NULL THEN 1 ELSE 0 END,
                er.confidence_score ASC,
                j.created_at ASC
            LIMIT ? OFFSET ?
        """
        with self._get_conn() as conn:
            rows = conn.execute(query, (limit, offset)).fetchall()
        return [self._row_to_job(row) for row in rows]
