from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from pipeline.storage.models import (
    DatasetRole,
    ExportKind,
    ExportStatus,
    JobStatus,
    SupervisionState,
)
from pipeline.storage.utils import (
    dumps_json,
    guess_mime_type,
    loads_json,
    new_id,
    path_to_storage_uri,
    sha256_bytes,
    sha256_file,
    storage_uri_to_path,
    utc_now_iso,
)


RAW_ROW_SCHEMA_VERSION = "raw_dataset_row.v1"
ELIGIBLE_SUPERVISION_STATES = (
    SupervisionState.XGBOOST_APPROVED.value,
    SupervisionState.HUMAN_APPROVED.value,
    SupervisionState.HUMAN_CORRECTED.value,
    SupervisionState.LLM_CORRECTED.value,
)


class DatasetRepository:
    def register_augmented_dataset(
        self,
        dataset_role: str,
        source_system: str,
        target_schema_version: str,
        bundle_path: str,
        manifest: Optional[Dict[str, Any] | str] = None,
        source_run_id: Optional[str] = None,
        row_count: int = 0,
        quarantined_count: int = 0,
    ) -> Dict[str, Any]:
        dataset_role_value = (
            dataset_role.value
            if isinstance(dataset_role, DatasetRole)
            else DatasetRole(dataset_role).value
        )
        bundle_file = Path(bundle_path).resolve()
        if not bundle_file.exists() or not bundle_file.is_file():
            raise ValueError(f"Bundle file not found: {bundle_file}")

        dataset_version_id = new_id()
        created_at = utc_now_iso()
        dataset_root = Path(self.artifacts_root) / "datasets" / dataset_version_id
        dataset_root.mkdir(parents=True, exist_ok=True)
        manifest_path = dataset_root / "manifest.json"

        if manifest is None:
            manifest_payload = {}
            manifest_bytes = None
        elif isinstance(manifest, dict):
            manifest_payload = dict(manifest)
            manifest_bytes = None
        else:
            manifest_file = Path(manifest).resolve()
            if not manifest_file.exists() or not manifest_file.is_file():
                raise ValueError(f"Manifest file not found: {manifest_file}")
            manifest_bytes = manifest_file.read_bytes()
            manifest_payload = loads_json(manifest_bytes.decode("utf-8"), {})

        if manifest_bytes is None:
            manifest_payload = {
                "dataset_version_id": dataset_version_id,
                "dataset_role": dataset_role_value,
                "source_system": source_system,
                "source_run_id": source_run_id,
                "target_schema_version": target_schema_version,
                "row_count": row_count,
                "quarantined_count": quarantined_count,
                "created_at": created_at,
                **manifest_payload,
            }
            manifest_bytes = json.dumps(
                manifest_payload,
                ensure_ascii=False,
                indent=2,
            ).encode("utf-8")
        manifest_path.write_bytes(manifest_bytes)

        with self._get_conn() as conn:
            manifest_artifact_id = self._insert_file_artifact(
                conn=conn,
                path=manifest_path,
                artifact_role="AUGMENTED_DATASET_MANIFEST",
                producer_run_id=dataset_version_id,
                metadata={"dataset_version_id": dataset_version_id},
                created_at=created_at,
            )
            bundle_artifact_id = self._insert_file_artifact(
                conn=conn,
                path=bundle_file,
                artifact_role="AUGMENTED_DATASET_BUNDLE",
                producer_run_id=dataset_version_id,
                metadata={"dataset_version_id": dataset_version_id},
                created_at=created_at,
            )
            conn.execute(
                """
                INSERT INTO dataset_versions(
                    id, dataset_role, source_system, source_run_id,
                    manifest_artifact_id, bundle_artifact_id, row_count,
                    quarantined_count, target_schema_version, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset_version_id,
                    dataset_role_value,
                    source_system,
                    source_run_id,
                    manifest_artifact_id,
                    bundle_artifact_id,
                    row_count,
                    quarantined_count,
                    target_schema_version,
                    created_at,
                ),
            )
        return self.get_augmented_dataset(dataset_version_id)

    def register_dataset_item(
        self,
        dataset_version_id: str,
        input_artifact_path: str,
        output_artifact_path: str,
        source_document_id: Optional[str] = None,
        source_skeleton_id: Optional[str] = None,
        meta_artifact_path: Optional[str] = None,
        is_quarantined: bool = False,
        quality_flags: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        created_at = utc_now_iso()
        with self._get_conn() as conn:
            version = conn.execute(
                "SELECT id FROM dataset_versions WHERE id = ?",
                (dataset_version_id,),
            ).fetchone()
            if not version:
                raise ValueError(f"Dataset version not found: {dataset_version_id}")

            item_id = new_id()
            input_artifact_id = self._insert_file_artifact(
                conn=conn,
                path=Path(input_artifact_path).resolve(),
                artifact_role="DATASET_ITEM_INPUT",
                producer_run_id=dataset_version_id,
                metadata={"dataset_version_id": dataset_version_id, "item_id": item_id},
                created_at=created_at,
            )
            output_artifact_id = self._insert_file_artifact(
                conn=conn,
                path=Path(output_artifact_path).resolve(),
                artifact_role="DATASET_ITEM_OUTPUT",
                producer_run_id=dataset_version_id,
                metadata={"dataset_version_id": dataset_version_id, "item_id": item_id},
                created_at=created_at,
            )
            meta_artifact_id = None
            if meta_artifact_path:
                meta_artifact_id = self._insert_file_artifact(
                    conn=conn,
                    path=Path(meta_artifact_path).resolve(),
                    artifact_role="DATASET_ITEM_META",
                    producer_run_id=dataset_version_id,
                    metadata={"dataset_version_id": dataset_version_id, "item_id": item_id},
                    created_at=created_at,
                )

            conn.execute(
                """
                INSERT INTO dataset_items(
                    id, dataset_version_id, source_document_id, source_skeleton_id,
                    input_artifact_id, output_artifact_id, meta_artifact_id,
                    is_quarantined, quality_flags_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item_id,
                    dataset_version_id,
                    source_document_id,
                    source_skeleton_id,
                    input_artifact_id,
                    output_artifact_id,
                    meta_artifact_id,
                    1 if is_quarantined else 0,
                    dumps_json(quality_flags),
                    created_at,
                ),
            )
        return {
            "dataset_item_id": item_id,
            "dataset_version_id": dataset_version_id,
            "is_quarantined": is_quarantined,
            "created_at": created_at,
        }

    def create_raw_export_snapshot(
        self,
        filters: Optional[Dict[str, Any]] = None,
        created_by: Optional[str] = None,
        note: Optional[str] = None,
    ) -> Dict[str, Any]:
        filters = {
            "completed_only": True,
            "include_unreviewed": True,
            "include_augmented": False,
            "augmentation_eligible_only": False,
            "document_ids": None,
            "created_from": None,
            "created_to": None,
            **(filters or {}),
        }
        if filters.get("include_augmented"):
            raise ValueError("Raw exports cannot include augmented datasets")

        snapshot_id = new_id()
        created_at = utc_now_iso()
        export_root = Path(self.artifacts_root) / "exports" / "raw" / snapshot_id
        export_root.mkdir(parents=True, exist_ok=True)
        rows = self._collect_raw_export_rows(filters)

        manifest = {
            "snapshot_id": snapshot_id,
            "export_kind": ExportKind.RAW_REAL_DOCS.value,
            "status": ExportStatus.READY.value,
            "row_schema_version": RAW_ROW_SCHEMA_VERSION,
            "filters": filters,
            "row_count": len(rows),
            "created_by": created_by,
            "note": note,
            "created_at": created_at,
            "completed_at": created_at,
        }

        rows_path = export_root / "rows.jsonl"
        rows_bytes = "\n".join(
            json.dumps(row, ensure_ascii=False) for row in rows
        ).encode("utf-8")
        rows_path.write_bytes(rows_bytes)

        manifest_path = export_root / "manifest.json"
        manifest_bytes = json.dumps(
            manifest, ensure_ascii=False, indent=2
        ).encode("utf-8")
        manifest_path.write_bytes(manifest_bytes)

        zip_path = export_root / "bundle.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.write(manifest_path, arcname="manifest.json")
            archive.write(rows_path, arcname="rows.jsonl")

        now = utc_now_iso()
        manifest_artifact_id = new_id()
        bundle_artifact_id = new_id()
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
                    manifest_artifact_id,
                    "RAW_EXPORT_MANIFEST",
                    "json",
                    "application/json",
                    path_to_storage_uri(manifest_path),
                    sha256_bytes(manifest_bytes),
                    len(manifest_bytes),
                    snapshot_id,
                    dumps_json({"snapshot_id": snapshot_id}),
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO artifacts(
                    id, artifact_role, artifact_format, mime_type, storage_uri,
                    sha256, size_bytes, producer_run_id, metadata_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    bundle_artifact_id,
                    "RAW_EXPORT_BUNDLE",
                    "zip",
                    "application/zip",
                    path_to_storage_uri(zip_path),
                    sha256_file(zip_path),
                    zip_path.stat().st_size,
                    snapshot_id,
                    dumps_json({"snapshot_id": snapshot_id}),
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO dataset_export_snapshots(
                    id, export_kind, status, request_filters_json, row_schema_version,
                    manifest_artifact_id, bundle_artifact_id, row_count, created_by,
                    error, created_at, started_at, completed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?)
                """,
                (
                    snapshot_id,
                    ExportKind.RAW_REAL_DOCS.value,
                    ExportStatus.READY.value,
                    dumps_json(filters),
                    RAW_ROW_SCHEMA_VERSION,
                    manifest_artifact_id,
                    bundle_artifact_id,
                    len(rows),
                    created_by,
                    created_at,
                    created_at,
                    created_at,
                ),
            )
        return self.get_raw_export_snapshot(snapshot_id)

    def get_raw_export_snapshot(self, snapshot_id: str) -> Optional[Dict[str, Any]]:
        with self._get_conn() as conn:
            row = conn.execute(
                """
                SELECT * FROM dataset_export_snapshots
                WHERE id = ? AND export_kind = ?
                """,
                (snapshot_id, ExportKind.RAW_REAL_DOCS.value),
            ).fetchone()
        if not row:
            return None
        return {
            "snapshot_id": row["id"],
            "export_kind": row["export_kind"],
            "status": row["status"],
            "row_schema_version": row["row_schema_version"],
            "row_count": row["row_count"],
            "filters": loads_json(row["request_filters_json"], {}),
            "manifest_artifact_id": row["manifest_artifact_id"],
            "bundle_artifact_id": row["bundle_artifact_id"],
            "created_by": row["created_by"],
            "created_at": row["created_at"],
            "completed_at": row["completed_at"],
            "error": row["error"],
        }

    def get_export_bundle_path(self, snapshot_id: str) -> Optional[Path]:
        with self._get_conn() as conn:
            row = conn.execute(
                """
                SELECT a.storage_uri
                FROM dataset_export_snapshots s
                JOIN artifacts a ON a.id = s.bundle_artifact_id
                WHERE s.id = ?
                """,
                (snapshot_id,),
            ).fetchone()
        if not row:
            return None
        return storage_uri_to_path(row["storage_uri"])

    def list_augmented_datasets(
        self,
        dataset_role: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        params: List[Any] = []
        where = ""
        if dataset_role:
            where = "WHERE dv.dataset_role = ?"
            params.append(dataset_role)
        params.extend([limit, offset])
        with self._get_conn() as conn:
            rows = conn.execute(
                f"""
                SELECT dv.*, a.storage_uri, a.sha256
                FROM dataset_versions dv
                JOIN artifacts a ON a.id = dv.bundle_artifact_id
                {where}
                ORDER BY dv.created_at DESC
                LIMIT ? OFFSET ?
                """,
                params,
            ).fetchall()
        return [self._dataset_row_to_dict(row, include_bundle=False) for row in rows]

    def get_augmented_dataset(self, dataset_version_id: str) -> Optional[Dict[str, Any]]:
        with self._get_conn() as conn:
            row = conn.execute(
                """
                SELECT dv.*, a.storage_uri, a.sha256
                FROM dataset_versions dv
                JOIN artifacts a ON a.id = dv.bundle_artifact_id
                WHERE dv.id = ?
                """,
                (dataset_version_id,),
            ).fetchone()
        if not row:
            return None
        return self._dataset_row_to_dict(row, include_bundle=True)

    def get_augmented_bundle_path(self, dataset_version_id: str) -> Optional[Path]:
        dataset = self.get_augmented_dataset(dataset_version_id)
        if not dataset:
            return None
        return storage_uri_to_path(dataset["bundle_artifact"]["storage_uri"])

    def admin_dataset_status(self) -> Dict[str, Any]:
        stats = self.queue_stats()
        readiness = {
            "completed_real_docs_with_extraction": 0,
            "raw_export_eligible_docs": 0,
            "augmentation_eligible_docs": 0,
        }
        supervision_state_counts = {state.value: 0 for state in SupervisionState}
        initial_outcome_bucket_counts = {
            "UNKNOWN": 0,
            "INITIALLY_CORRECT": 0,
            "INITIALLY_WRONG": 0,
        }
        with self._get_conn() as conn:
            rows = conn.execute(self._job_query()).fetchall()
        for row in rows:
            if self.get_current_canonical_truth(row["id"]) is not None and row["status"] in (
                JobStatus.COMPLETED.value,
                JobStatus.COMPLETED_PARTIAL.value,
            ):
                readiness["completed_real_docs_with_extraction"] += 1
                readiness["raw_export_eligible_docs"] += 1
            state = row["current_supervision_state"]
            supervision_state_counts[state] = supervision_state_counts.get(state, 0) + 1
            bucket = row["initial_outcome_bucket"]
            initial_outcome_bucket_counts[bucket] = (
                initial_outcome_bucket_counts.get(bucket, 0) + 1
            )
            if row["augmentation_eligible"]:
                readiness["augmentation_eligible_docs"] += 1

        return {
            "generated_at": utc_now_iso(),
            "job_status_counts": {
                status.value: stats.get(f"{status.value.lower()}_count", 0)
                for status in JobStatus
            },
            "supervision_state_counts": supervision_state_counts,
            "initial_outcome_bucket_counts": initial_outcome_bucket_counts,
            "dataset_readiness": readiness,
        }

    def _collect_raw_export_rows(self, filters: Dict[str, Any]) -> List[Dict[str, Any]]:
        params: List[Any] = []
        where_clauses = [
            "j.latest_extraction_run_id IS NOT NULL",
            """EXISTS (
                SELECT 1
                FROM extraction_outputs eo
                WHERE eo.document_id = j.document_id
                  AND eo.output_role = 'CURRENT_CANONICAL_TRUTH'
                  AND eo.is_current = 1
            )""",
        ]
        if filters.get("completed_only", True):
            where_clauses.append("j.status IN ('COMPLETED', 'COMPLETED_PARTIAL')")
        if not filters.get("include_unreviewed", True):
            where_clauses.append("COALESCE(le.applied_state, 'UNREVIEWED') <> 'UNREVIEWED'")
        if filters.get("augmentation_eligible_only", False):
            placeholders = ", ".join("?" for _ in ELIGIBLE_SUPERVISION_STATES)
            where_clauses.append(
                f"COALESCE(le.applied_state, 'UNREVIEWED') IN ({placeholders})"
            )
            params.extend(ELIGIBLE_SUPERVISION_STATES)
        document_ids = filters.get("document_ids")
        if document_ids:
            placeholders = ", ".join("?" for _ in document_ids)
            where_clauses.append(f"j.document_id IN ({placeholders})")
            params.extend(document_ids)
        created_from = filters.get("created_from")
        if created_from:
            where_clauses.append("j.created_at >= ?")
            params.append(created_from)
        created_to = filters.get("created_to")
        if created_to:
            where_clauses.append("j.created_at <= ?")
            params.append(created_to)

        query = self._job_query(where_clause=f"WHERE {' AND '.join(where_clauses)}")
        query += " ORDER BY j.created_at ASC"
        rows: List[Dict[str, Any]] = []
        with self._get_conn() as conn:
            job_rows = conn.execute(query, params).fetchall()
            for row in job_rows:
                source_artifact = conn.execute(
                    """
                    SELECT a.id, a.storage_uri, a.sha256
                    FROM documents d
                    JOIN artifacts a ON a.id = d.source_artifact_id
                    WHERE d.id = ?
                    """,
                    (row["document_id"],),
                ).fetchone()
                markdown_artifact = conn.execute(
                    """
                    SELECT id, storage_uri, sha256
                    FROM artifacts
                    WHERE artifact_role = 'DOCUMENT_MARKDOWN'
                      AND producer_run_id = ?
                    ORDER BY created_at DESC
                    LIMIT 1
                    """,
                    (row["id"],),
                ).fetchone()
                raw_response_artifact = conn.execute(
                    """
                    SELECT a.id, a.storage_uri, a.sha256
                    FROM extraction_runs er
                    LEFT JOIN artifacts a ON a.id = er.raw_llm_response_artifact_id
                    WHERE er.id = ?
                    """,
                    (row["latest_extraction_run_id"],),
                ).fetchone()
                token_logprob_artifact = conn.execute(
                    """
                    SELECT a.id, a.storage_uri, a.sha256
                    FROM extraction_runs er
                    LEFT JOIN artifacts a ON a.id = er.token_logprob_artifact_id
                    WHERE er.id = ?
                    """,
                    (row["latest_extraction_run_id"],),
                ).fetchone()
                document_row = conn.execute(
                    """
                    SELECT source_file_name, source_media_type, source_sha256, created_at
                    FROM documents WHERE id = ?
                    """,
                    (row["document_id"],),
                ).fetchone()
                er_row = conn.execute(
                    """
                    SELECT provider, model_name, model_version, confidence_score,
                           confidence_label, completed_at
                    FROM extraction_runs
                    WHERE id = ?
                    """,
                    (row["latest_extraction_run_id"],),
                ).fetchone()
                original_output = conn.execute(
                    """
                    SELECT json_payload
                    FROM extraction_outputs
                    WHERE extraction_run_id = ?
                      AND output_role = 'ORIGINAL_LLM_OUTPUT'
                    ORDER BY created_at ASC
                    LIMIT 1
                    """,
                    (row["latest_extraction_run_id"],),
                ).fetchone()
                current_truth = conn.execute(
                    """
                    SELECT json_payload
                    FROM extraction_outputs
                    WHERE document_id = ?
                      AND output_role = 'CURRENT_CANONICAL_TRUTH'
                      AND is_current = 1
                    ORDER BY created_at DESC
                    LIMIT 1
                    """,
                    (row["document_id"],),
                ).fetchone()
                latest_event = conn.execute(
                    """
                    SELECT id, actor_type, actor_id, applied_state, reason_code, notes, created_at
                    FROM supervision_events
                    WHERE document_id = ?
                    ORDER BY created_at DESC, id DESC
                    LIMIT 1
                    """,
                    (row["document_id"],),
                ).fetchone()

                rows.append(
                    {
                        "row_type": "raw_real_document",
                        "row_schema_version": RAW_ROW_SCHEMA_VERSION,
                        "document": {
                            "document_id": row["document_id"],
                            "job_id": row["id"],
                            "source_file_name": (
                                loads_json(row["metadata"], {}).get("original_file_name")
                                or document_row["source_file_name"]
                            ),
                            "source_media_type": document_row["source_media_type"],
                            "source_sha256": document_row["source_sha256"],
                        },
                        "artifacts": {
                            "source_file": self._artifact_ref(source_artifact),
                            "document_markdown": self._artifact_ref(markdown_artifact),
                            "raw_llm_response": self._artifact_ref(raw_response_artifact),
                            "token_logprobs": self._artifact_ref(token_logprob_artifact),
                        },
                        "extraction": {
                            "extraction_run_id": row["latest_extraction_run_id"],
                            "provider": er_row["provider"],
                            "model_name": er_row["model_name"],
                            "model_version": er_row["model_version"],
                            "confidence_score": er_row["confidence_score"],
                            "confidence_label": er_row["confidence_label"],
                            "original_llm_output": loads_json(
                                original_output["json_payload"] if original_output else None,
                                {},
                            ),
                            "current_canonical_truth": loads_json(
                                current_truth["json_payload"] if current_truth else None,
                                {},
                            ),
                        },
                        "supervision": {
                            "current_supervision_state": row["current_supervision_state"],
                            "initial_outcome_bucket": row["initial_outcome_bucket"],
                            "augmentation_eligible": bool(row["augmentation_eligible"]),
                            "latest_event": {
                                "event_id": latest_event["id"],
                                "actor_type": latest_event["actor_type"],
                                "actor_id": latest_event["actor_id"],
                                "applied_state": latest_event["applied_state"],
                                "reason_code": latest_event["reason_code"],
                                "notes": latest_event["notes"],
                                "created_at": latest_event["created_at"],
                            }
                            if latest_event
                            else None,
                        },
                        "timestamps": {
                            "document_created_at": document_row["created_at"],
                            "extraction_completed_at": er_row["completed_at"],
                        },
                    }
                )
        return rows

    def _artifact_ref(self, row) -> Optional[Dict[str, Any]]:
        if not row:
            return None
        return {
            "artifact_id": row["id"],
            "storage_uri": row["storage_uri"],
            "sha256": row["sha256"],
        }

    def _dataset_row_to_dict(self, row, include_bundle: bool) -> Dict[str, Any]:
        payload = {
            "dataset_version_id": row["id"],
            "dataset_role": row["dataset_role"],
            "source_system": row["source_system"],
            "source_run_id": row["source_run_id"],
            "target_schema_version": row["target_schema_version"],
            "row_count": row["row_count"],
            "quarantined_count": row["quarantined_count"],
            "created_at": row["created_at"],
        }
        if include_bundle:
            payload["bundle_artifact"] = {
                "artifact_id": row["bundle_artifact_id"],
                "storage_uri": row["storage_uri"],
                "sha256": row["sha256"],
            }
        return payload

    def _insert_file_artifact(
        self,
        conn,
        path: Path,
        artifact_role: str,
        producer_run_id: str,
        metadata: Optional[Dict[str, Any]],
        created_at: str,
    ) -> str:
        if not path.exists() or not path.is_file():
            raise ValueError(f"Artifact file not found: {path}")
        artifact_id = new_id()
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
                artifact_role,
                path.suffix.lstrip(".") or "bin",
                guess_mime_type(path),
                path_to_storage_uri(path),
                sha256_file(path),
                path.stat().st_size,
                producer_run_id,
                dumps_json(metadata),
                created_at,
            ),
        )
        return artifact_id
