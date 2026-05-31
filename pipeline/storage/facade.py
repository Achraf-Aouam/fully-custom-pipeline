from __future__ import annotations

from pipeline.storage.bootstrap import SchemaBootstrap
from pipeline.storage.dataset_repository import DatasetRepository
from pipeline.storage.job_repository import JobRepository
from pipeline.storage.lineage_repository import LineageRepository
from pipeline.storage.models import (
    DatasetRole,
    ExportKind,
    ExportStatus,
    InitialOutcomeBucket,
    Job,
    JobStatus,
    OutputRole,
    SupervisionState,
)
from pipeline.storage.template_repository import TemplateRepository


class JobStore(
    SchemaBootstrap,
    JobRepository,
    LineageRepository,
    DatasetRepository,
    TemplateRepository,
):
    JobStatus = JobStatus
    SupervisionState = SupervisionState
    InitialOutcomeBucket = InitialOutcomeBucket


__all__ = [
    "DatasetRole",
    "ExportKind",
    "ExportStatus",
    "InitialOutcomeBucket",
    "Job",
    "JobStatus",
    "JobStore",
    "OutputRole",
    "SupervisionState",
]
