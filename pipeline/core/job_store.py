"""
Compatibility shim for the storage facade.

The canonical storage implementation now lives under `pipeline.storage`.
This module remains so the existing pipeline imports do not have to change
all at once while the new lineage-first repositories become the source of
truth.
"""

from pipeline.storage import (
    DatasetRole,
    ExportKind,
    ExportStatus,
    InitialOutcomeBucket,
    Job,
    JobStatus,
    JobStore,
    OutputRole,
    SupervisionState,
)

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
