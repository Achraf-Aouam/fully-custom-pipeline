"""
Result receiver for the unified async pipeline.

Runs in the main process and consumes JobResult items from the ResultQueue.
Updates job status in SQLite, runs per-job KIE, writes key_info.json, and
fires optional webhooks / callbacks.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
from pathlib import Path
from typing import Optional, Callable, Dict, Any

from pipeline.core.queue import ResultQueue, JobResult
from pipeline.core.job_store import JobStore, JobStatus
from pipeline.stages.key_info_extractor import KeyInfoExtractor, KIEResult
from configs.key_info_config import KeyInfoConfig

logger = logging.getLogger(__name__)


class ResultReceiver:
    ALLOWED_OVERRIDES = {
        "key_info_llm_model",
        "llm_provider",
        "llm_api_key",
        "llm_base_url",
        "thinking_mode",
        "temperature",
        "max_tokens",
        "top_p",
        "timeout",
        "system_prompt",
        "extraction_keys",
        "regex_patterns",
        "regex_descriptions",
        "validation_rules",
        "force_prompt",
        "validate_json_output",
        "clean_json_output",
        "fill_missing_with_null",
        "max_retries",
        "retry_with_simpler_prompt",
        "fallback_to_regex_only",
    }

    def __init__(
        self,
        result_queue: ResultQueue,
        job_store: JobStore,
        global_kie_config: KeyInfoConfig,
        on_status_change: Optional[Callable[[str, JobStatus], None]] = None,
        on_broadcast: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        self._queue = result_queue
        self._store = job_store
        self._global_kie_config = global_kie_config
        self._on_status_change = on_status_change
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
            self._thread.join(timeout=10.0)

    @property
    def is_alive(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def _run_loop(self):
        while not self._stop_event.is_set():
            try:
                result: JobResult = self._queue.get(timeout=1.0)
            except queue.Empty:
                continue
            except Exception:
                continue
            self._handle_result(result)

    def _handle_result(self, result: JobResult):
        if result.status == "failed":
            self._store.update_status(
                result.job_id,
                JobStatus.FAILED,
                error=result.error,
            )
            self._fire_webhook(result.job_id)
            self._notify(result.job_id, JobStatus.FAILED)
            self._broadcast_status(result.job_id, JobStatus.FAILED)
            return

        final_status = JobStatus.COMPLETED

        if result.markdown_path:
            try:
                self._store.register_markdown_artifact(result.job_id, result.markdown_path)
            except Exception as exc:
                logger.warning(
                    "Failed to register markdown artifact for job %s: %s",
                    result.job_id,
                    exc,
                )

        if result.kie_config is not None and result.markdown_path:
            self._store.update_status(result.job_id, JobStatus.KIE_RUNNING)
            self._notify(result.job_id, JobStatus.KIE_RUNNING)
            self._broadcast_status(result.job_id, JobStatus.KIE_RUNNING)
            try:
                self._run_kie(result)
                self._store.update_status(result.job_id, JobStatus.COMPLETED)
                final_status = JobStatus.COMPLETED
            except Exception as exc:
                try:
                    self._store.register_extraction_failure(
                        result.job_id,
                        result.kie_config,
                        str(exc),
                    )
                except Exception as lineage_exc:
                    logger.warning(
                        "Failed to register extraction failure for job %s: %s",
                        result.job_id,
                        lineage_exc,
                    )
                self._store.update_status(
                    result.job_id,
                    JobStatus.COMPLETED_PARTIAL,
                    error=f"KIE failed: {exc}",
                )
                final_status = JobStatus.COMPLETED_PARTIAL
        else:
            self._store.update_status(result.job_id, JobStatus.COMPLETED)
            final_status = JobStatus.COMPLETED

        self._fire_webhook(result.job_id)
        self._notify(result.job_id, final_status)
        self._broadcast_status(result.job_id, final_status)

    def _run_kie(self, result: JobResult):
        merged = self._merge_kie_config(self._global_kie_config, result.kie_config)
        extractor = KeyInfoExtractor(config=merged)

        markdown_path = Path(result.markdown_path)
        markdown = markdown_path.read_text(encoding="utf-8")
        kie_result = extractor.process(markdown)

        # Write key_info.json (unchanged behaviour)
        output_path = Path(result.output_dir) / "key_info.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(kie_result.key_info, f, indent=2, ensure_ascii=False)

        self._store.register_extraction_success(
            job_id=result.job_id,
            kie_result=kie_result,
            kie_config=merged.to_dict(),
        )

    def _merge_kie_config(
        self, base: KeyInfoConfig, overrides: Optional[Dict[str, Any]]
    ) -> KeyInfoConfig:
        base_config = base.to_dict() if base else KeyInfoConfig().to_dict()
        if overrides:
            for key, value in overrides.items():
                if key in self.ALLOWED_OVERRIDES:
                    base_config[key] = value
        return KeyInfoConfig.from_dict(base_config)

    def _fire_webhook(self, job_id: str):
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
            pass

    def _notify(self, job_id: str, status: JobStatus):
        if self._on_status_change:
            self._on_status_change(job_id, status)

    def _broadcast_status(self, job_id: str, status: JobStatus) -> None:
        if not self._on_broadcast:
            return
        try:
            job = self._store.get_job(job_id)
            duration = job.duration_seconds if job else None
            self._on_broadcast({
                "event": "job_status_changed",
                "job_id": job_id,
                "status": status.value,
                "duration_seconds": duration,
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
