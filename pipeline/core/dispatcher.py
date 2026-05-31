"""
Dispatcher component for the unified async pipeline.

Validates inputs, persists job records in SQLite, and enqueues lightweight
payloads for the worker pool. Acts as the single entry point for job
submission in Phase 1+.
"""

from __future__ import annotations

from pathlib import Path
import copy
from typing import Optional, Dict, Any

from pipeline.core.job_store import JobStore, JobStatus
from pipeline.core.queue import InputQueue, JobPayload, QueueFullError


ALLOWED_KIE_KEYS = {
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

DEFAULT_KIE_CONFIG: Dict[str, Any] = {
    "key_info_llm_model": None,
    "llm_provider": None,
    "llm_api_key": None,
    "llm_base_url": None,
    "thinking_mode": None,
    "temperature": None,
    "max_tokens": None,
    "top_p": None,
    "timeout": None,
    "system_prompt": None,
    "extraction_keys": [],
    "regex_patterns": {},
    "regex_descriptions": {},
    "validation_rules": {},
    "force_prompt": None,
    "validate_json_output": None,
    "clean_json_output": None,
    "fill_missing_with_null": None,
    "max_retries": None,
    "retry_with_simpler_prompt": None,
    "fallback_to_regex_only": None,
}


class Dispatcher:
    """
    Validates submissions, writes PENDING jobs, and enqueues JobPayloads.
    """

    def __init__(self, job_store: JobStore, input_queue: InputQueue):
        self._store = job_store
        self._queue = input_queue

    def submit(
        self,
        input_path: str,
        output_dir: str,
        source: str = "api",
        kie_config: Optional[Dict[str, Any]] = None,
        webhook_url: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        input_file, output_path = self._validate_paths(input_path, output_dir)
        normalized_kie = self._normalize_kie_config(kie_config)

        if not source or not isinstance(source, str):
            raise ValueError("source must be a non-empty string")

        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("metadata must be a dict if provided")

        job_id = self._store.create_job(
            input_path=str(input_file),
            output_dir=str(output_path),
            source=source,
            kie_config=normalized_kie,
            webhook_url=webhook_url,
            metadata=metadata or {},
        )

        payload = JobPayload(
            job_id=job_id,
            input_path=str(input_file),
            output_dir=str(output_path),
            kie_config=normalized_kie,
        )

        try:
            self._queue.put(payload)
        except QueueFullError:
            # Mark the job as failed so it does not remain PENDING forever.
            self._store.update_status(
                job_id,
                JobStatus.FAILED,
                error="Queue full: job was not enqueued",
            )
            raise

        return job_id

    @property
    def queue_size(self) -> int:
        return self._queue.qsize()

    def _validate_paths(self, input_path: str, output_dir: str) -> tuple[Path, Path]:
        if not input_path:
            raise ValueError("input_path must be provided")
        input_file = Path(input_path).expanduser().resolve()
        if not input_file.exists() or not input_file.is_file():
            raise FileNotFoundError(f"Input file not found: {input_file}")

        if not output_dir:
            raise ValueError("output_dir must be provided")
        output_path = Path(output_dir).expanduser().resolve()
        if output_path.exists() and not output_path.is_dir():
            raise ValueError(f"output_dir is not a directory: {output_path}")

        try:
            output_path.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            raise ValueError(f"output_dir is not writable: {output_path}") from exc

        return input_file, output_path

    def _normalize_kie_config(
        self, kie_config: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        if kie_config is None:
            return None
        if not isinstance(kie_config, dict):
            raise ValueError("kie_config must be a dict if provided")

        unknown = set(kie_config.keys()) - ALLOWED_KIE_KEYS
        if unknown:
            raise ValueError(
                f"kie_config contains unsupported keys: {sorted(unknown)}"
            )

        self._validate_kie_config_types(kie_config)

        return copy.deepcopy(kie_config)

    def _validate_kie_config_types(self, kie_config: Dict[str, Any]) -> None:
        for field in ("key_info_llm_model", "llm_provider", "llm_api_key", "llm_base_url"):
            if field in kie_config and kie_config[field] is not None:
                if not isinstance(kie_config[field], str):
                    raise ValueError(f"kie_config.{field} must be a string")

        for field in ("temperature", "top_p", "timeout"):
            if field in kie_config and kie_config[field] is not None:
                if not isinstance(kie_config[field], (int, float)):
                    raise ValueError(f"kie_config.{field} must be numeric")

        for field in ("max_tokens", "max_retries"):
            if field in kie_config and kie_config[field] is not None:
                if not isinstance(kie_config[field], int):
                    raise ValueError(f"kie_config.{field} must be an integer")

        for field in (
            "thinking_mode",
            "validate_json_output",
            "clean_json_output",
            "fill_missing_with_null",
            "retry_with_simpler_prompt",
            "fallback_to_regex_only",
        ):
            if field in kie_config and kie_config[field] is not None:
                if not isinstance(kie_config[field], bool):
                    raise ValueError(f"kie_config.{field} must be a boolean")

        if "system_prompt" in kie_config and kie_config["system_prompt"] is not None:
            if not isinstance(kie_config["system_prompt"], str):
                raise ValueError("kie_config.system_prompt must be a string")

        if "extraction_keys" in kie_config and kie_config["extraction_keys"] is not None:
            keys = kie_config["extraction_keys"]
            if not isinstance(keys, list) or not all(isinstance(k, str) for k in keys):
                raise ValueError("kie_config.extraction_keys must be a list of strings")

        for field in ("regex_patterns", "regex_descriptions", "validation_rules"):
            if field in kie_config and kie_config[field] is not None:
                value = kie_config[field]
                if not isinstance(value, dict) or not all(
                    isinstance(k, str) and isinstance(v, str)
                    for k, v in value.items()
                ):
                    raise ValueError(f"kie_config.{field} must be a dict of strings")

        if "force_prompt" in kie_config and kie_config["force_prompt"] is not None:
            if not isinstance(kie_config["force_prompt"], dict):
                raise ValueError("kie_config.force_prompt must be a dict if provided")
