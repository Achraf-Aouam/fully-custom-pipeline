from enum import Enum
from typing import Optional, List, Dict, Any

from pydantic import BaseModel, Field


class JobStatus(str, Enum):
    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    KIE_RUNNING = "KIE_RUNNING"
    COMPLETED = "COMPLETED"
    COMPLETED_PARTIAL = "COMPLETED_PARTIAL"
    FAILED = "FAILED"
    INTERRUPTED = "INTERRUPTED"
    TIMED_OUT = "TIMED_OUT"


class JobSubmitResponse(BaseModel):
    job_id: str
    status: str
    queue_position: Optional[int] = None
    estimated_wait_seconds: Optional[float] = None


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    file_name: Optional[str] = None
    input_path: Optional[str] = None
    output_dir: Optional[str] = None
    source: Optional[str] = None
    created_at: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    duration_seconds: Optional[float] = None
    error: Optional[str] = None
    result_summary: Optional[Dict[str, Any]] = None
    kie_config: Optional[Dict[str, Any]] = None
    metadata: Optional[Dict[str, Any]] = None
    confidence: Optional[float] = None
    document_id: Optional[str] = None
    extraction_run_id: Optional[str] = None
    current_supervision_state: Optional[str] = None
    initial_outcome_bucket: Optional[str] = None
    augmentation_eligible: Optional[bool] = None
    queue_position: Optional[int] = None
    estimated_wait_seconds: Optional[float] = None


class QueueStatsResponse(BaseModel):
    pending_count: int
    processing_count: int
    kie_running_count: int
    completed_count: int
    completed_partial_count: int
    failed_count: int
    interrupted_count: int
    timed_out_count: int
    avg_processing_time: Optional[float] = None
    queue_capacity: Optional[int] = None
    queue_utilization: Optional[float] = None


class KIETemplateRequest(BaseModel):
    name: str
    description: Optional[str] = ""
    system_prompt: Optional[str] = None
    extraction_keys: Optional[List[str]] = None
    validation_rules: Optional[Dict[str, Any]] = None
    regex_patterns: Optional[Dict[str, Any]] = None
    regex_descriptions: Optional[Dict[str, Any]] = None
    force_prompt: Optional[Dict[str, Any]] = None


class KIETemplateResponse(KIETemplateRequest):
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class JobResultsResponse(BaseModel):
    markdown: Optional[str] = None
    key_info: Optional[Dict[str, Any]] = None
    output_files: List[str] = Field(default_factory=list)


class ReviewRequest(BaseModel):
    corrected_key_info: Optional[Dict[str, Any]] = None  # null = "approve as-is"
    reviewer: Optional[str] = None


class ReviewResponse(BaseModel):
    job_id: str
    was_corrected: bool
    reviewed_at: str
    message: str
    current_supervision_state: Optional[str] = None
    augmentation_eligible: Optional[bool] = None


class ActorRef(BaseModel):
    type: str
    id: Optional[str] = None


class SupervisionEventRequest(BaseModel):
    applied_state: str
    actor: ActorRef
    correction_payload: Optional[Dict[str, Any]] = None
    reason_code: Optional[str] = None
    notes: Optional[str] = None
    supersedes_event_id: Optional[str] = None


class SupervisionEventResponse(BaseModel):
    event_id: str
    job_id: str
    document_id: str
    current_supervision_state: str
    initial_outcome_bucket: str
    augmentation_eligible: bool
    created_at: str


class RawExportFilters(BaseModel):
    completed_only: bool = True
    include_unreviewed: bool = True
    include_augmented: bool = False
    augmentation_eligible_only: bool = False
    document_ids: Optional[List[str]] = None
    created_from: Optional[str] = None
    created_to: Optional[str] = None


class RawExportCreateRequest(BaseModel):
    format: str = "jsonl_bundle"
    filters: RawExportFilters = Field(default_factory=RawExportFilters)
    created_by: Optional[str] = None
    note: Optional[str] = None


class RawExportSnapshotResponse(BaseModel):
    snapshot_id: str
    export_kind: str
    status: str
    row_schema_version: Optional[str] = None
    row_count: Optional[int] = None
    filters: Dict[str, Any] = Field(default_factory=dict)
    manifest_artifact_id: Optional[str] = None
    bundle_artifact_id: Optional[str] = None
    created_by: Optional[str] = None
    created_at: str
    completed_at: Optional[str] = None
    error: Optional[str] = None


class BundleArtifactResponse(BaseModel):
    artifact_id: str
    storage_uri: str
    sha256: str


class AugmentedDatasetResponse(BaseModel):
    dataset_version_id: str
    dataset_role: str
    source_system: str
    source_run_id: Optional[str] = None
    target_schema_version: str
    row_count: int
    quarantined_count: int = 0
    created_at: str
    bundle_artifact: Optional[BundleArtifactResponse] = None


class AdminDatasetStatusResponse(BaseModel):
    generated_at: str
    job_status_counts: Dict[str, int]
    supervision_state_counts: Dict[str, int]
    initial_outcome_bucket_counts: Dict[str, int]
    dataset_readiness: Dict[str, int]
