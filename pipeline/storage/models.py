from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional


class JobStatus(str, Enum):
    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    KIE_RUNNING = "KIE_RUNNING"
    COMPLETED = "COMPLETED"
    COMPLETED_PARTIAL = "COMPLETED_PARTIAL"
    FAILED = "FAILED"
    INTERRUPTED = "INTERRUPTED"
    TIMED_OUT = "TIMED_OUT"


class SupervisionState(str, Enum):
    UNREVIEWED = "UNREVIEWED"
    XGBOOST_APPROVED = "XGBOOST_APPROVED"
    HUMAN_APPROVED = "HUMAN_APPROVED"
    HUMAN_CORRECTED = "HUMAN_CORRECTED"
    LLM_CORRECTED = "LLM_CORRECTED"
    REJECTED = "REJECTED"


class InitialOutcomeBucket(str, Enum):
    UNKNOWN = "UNKNOWN"
    INITIALLY_CORRECT = "INITIALLY_CORRECT"
    INITIALLY_WRONG = "INITIALLY_WRONG"


class OutputRole(str, Enum):
    ORIGINAL_LLM_OUTPUT = "ORIGINAL_LLM_OUTPUT"
    CURRENT_CANONICAL_TRUTH = "CURRENT_CANONICAL_TRUTH"
    HUMAN_CORRECTION = "HUMAN_CORRECTION"
    LLM_CORRECTION = "LLM_CORRECTION"


class ExtractionRunStatus(str, Enum):
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"


class ExportKind(str, Enum):
    RAW_REAL_DOCS = "RAW_REAL_DOCS"
    AUGMENTED_DATASET = "AUGMENTED_DATASET"


class ExportStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    READY = "READY"
    FAILED = "FAILED"
    EXPIRED = "EXPIRED"


class DatasetRole(str, Enum):
    AUGMENTED_TRAIN = "AUGMENTED_TRAIN"
    AUGMENTED_EVAL = "AUGMENTED_EVAL"
    AUGMENTED_DEBUG = "AUGMENTED_DEBUG"


@dataclass
class Job:
    id: str
    document_id: str
    latest_extraction_run_id: Optional[str]
    input_path: str
    output_dir: str
    status: JobStatus
    source: str
    created_at: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    duration_seconds: Optional[float] = None
    error: Optional[str] = None
    kie_enabled: bool = False
    kie_config: Optional[Dict[str, Any]] = None
    webhook_url: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    result_summary: Optional[Dict[str, Any]] = None
    confidence: Optional[float] = None
    current_supervision_state: SupervisionState = SupervisionState.UNREVIEWED
    initial_outcome_bucket: InitialOutcomeBucket = InitialOutcomeBucket.UNKNOWN
    augmentation_eligible: bool = False
