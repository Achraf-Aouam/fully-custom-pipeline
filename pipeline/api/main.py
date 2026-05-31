import os
import json
import uuid
import asyncio
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional, Dict, Any

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    Form,
    HTTPException,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from configs.config_loader import ConfigLoader
from pipeline.core.pipeline_manager import PipelineManager
from pipeline.core.queue import QueueFullError
from pipeline.core.job_store import JobStatus, Job, SupervisionState
from pipeline.api import models as api_models
from pipeline.api.ws_manager import manager as ws_manager


UPLOAD_DIR = Path("input/uploads")
OUTPUT_ROOT = Path("output/jobs")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

pipeline_manager: Optional[PipelineManager] = None
_event_loop: Optional[asyncio.AbstractEventLoop] = None


def _key_info_config_to_payload(config_obj: Any) -> Dict[str, Any]:
    if not config_obj:
        return {}

    data = config_obj.to_dict() if hasattr(config_obj, "to_dict") else dict(config_obj)
    force_prompt = data.get("force_prompt")
    if isinstance(force_prompt, dict):
        serializable_force_prompt = dict(force_prompt)
        builder = serializable_force_prompt.get("user_prompt_builder")
        if callable(builder):
            serializable_force_prompt.pop("user_prompt_builder", None)
        data["force_prompt"] = serializable_force_prompt
    allowed = {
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
        "validation_rules",
        "regex_patterns",
        "regex_descriptions",
        "force_prompt",
        "validate_json_output",
        "clean_json_output",
        "fill_missing_with_null",
        "max_retries",
        "retry_with_simpler_prompt",
        "fallback_to_regex_only",
    }
    return {k: data.get(k) for k in allowed if data.get(k) is not None}


def _preset_kie_payload(preset_name: str) -> Optional[Dict[str, Any]]:
    if preset_name not in ConfigLoader.PRESET_MAP:
        return None
    preset = ConfigLoader.load_preset(preset_name)
    return _key_info_config_to_payload(preset.get("key_info"))


def _thread_broadcast(message: Dict[str, Any]) -> None:
    """Bridge: called from background threads, dispatches to the async event loop."""
    loop = _event_loop
    if loop is None or loop.is_closed():
        return
    asyncio.run_coroutine_threadsafe(ws_manager.broadcast(message), loop)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline_manager, _event_loop
    _event_loop = asyncio.get_running_loop()
    pipeline_manager = PipelineManager(
        pipeline_preset=os.getenv("PIPELINE_PRESET", "high_quality"),
        num_workers=int(os.getenv("PIPELINE_NUM_WORKERS", "1")),
        db_path=os.getenv("PIPELINE_DB_PATH", "output/pipeline_jobs.db"),
        queue_maxsize=int(os.getenv("PIPELINE_QUEUE_MAXSIZE", "100")),
        on_broadcast=_thread_broadcast,
    )
    pipeline_manager.start()
    try:
        yield
    finally:
        pipeline_manager.stop()
        _event_loop = None


app = FastAPI(title="Document Pipeline API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _require_manager() -> PipelineManager:
    if not pipeline_manager:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    return pipeline_manager


def _resolve_input(file: Optional[UploadFile], input_path: Optional[str]) -> Path:
    if file and input_path:
        raise HTTPException(
            status_code=400, detail="Provide either file or input_path, not both"
        )
    if file:
        filename = file.filename or "upload"
        suffix = Path(filename).suffix
        target = UPLOAD_DIR / f"{uuid.uuid4()}{suffix}"
        try:
            with open(target, "wb") as f:
                shutil.copyfileobj(file.file, f)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to save upload: {exc}")
        return target
    if input_path:
        path = Path(input_path).expanduser().resolve()
        if not path.exists() or not path.is_file():
            raise HTTPException(status_code=404, detail=f"File not found: {path}")
        return path
    raise HTTPException(status_code=400, detail="Must provide file or input_path")


def _resolve_kie_config(
    kie_template: Optional[str],
    kie_config: Optional[str],
) -> Optional[Dict[str, Any]]:
    if kie_template and kie_config:
        raise HTTPException(
            status_code=400, detail="Provide kie_template or kie_config, not both"
        )

    manager = _require_manager()

    if kie_template:
        template = manager.job_store.get_kie_template(kie_template)
        preset_payload = _preset_kie_payload(kie_template)
        if not template:
            if preset_payload is not None:
                return preset_payload
            raise HTTPException(
                status_code=404, detail=f"KIE template not found: {kie_template}"
            )

        force_prompt = template.get("force_prompt")
        if isinstance(force_prompt, dict) and not (
            force_prompt.get("user_prompt_template") or force_prompt.get("user_prompt")
        ):
            if preset_payload:
                preset_force = preset_payload.get("force_prompt")
                if isinstance(preset_force, dict):
                    user_prompt_template = preset_force.get("user_prompt_template")
                    if not user_prompt_template:
                        builder = preset_force.get("user_prompt_builder")
                        if callable(builder):
                            try:
                                user_prompt_template = builder("{document_content}")
                            except Exception:
                                user_prompt_template = None
                    if user_prompt_template:
                        force_prompt = {
                            **force_prompt,
                            "user_prompt_template": user_prompt_template,
                        }

        allowed = {
            "system_prompt",
            "extraction_keys",
            "validation_rules",
            "regex_patterns",
            "regex_descriptions",
            "force_prompt",
        }
        resolved = {k: template.get(k) for k in allowed if template.get(k) is not None}
        if force_prompt is not None:
            resolved["force_prompt"] = force_prompt
        if preset_payload:
            for key, value in preset_payload.items():
                if key not in resolved or resolved.get(key) in (None, [], {}, ""):
                    resolved[key] = value
        return resolved

    if kie_config:
        try:
            return json.loads(kie_config)
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="kie_config must be valid JSON")

    return None


def _make_output_dir(job_id: str) -> str:
    out_dir = OUTPUT_ROOT / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    return str(out_dir)


def _estimate_wait_seconds(
    position: Optional[int], stats: Dict[str, Any]
) -> Optional[float]:
    if not position or position < 1:
        return None
    avg = stats.get("avg_processing_time")
    if avg is None:
        return None
    workers = _require_manager().worker_pool.health_check().get("alive", 1) or 1
    return max(0.0, float(avg) * max(0, position - 1) / workers)


def _job_to_response(job: Job) -> Dict[str, Any]:
    file_name = None
    if isinstance(job.metadata, dict):
        file_name = job.metadata.get("original_file_name") or job.metadata.get(
            "file_name"
        )
    if not file_name and job.input_path:
        try:
            file_name = Path(job.input_path).name
        except Exception:
            file_name = str(job.input_path)

    return {
        "job_id": job.id,
        "status": job.status.value,
        "file_name": file_name,
        "input_path": job.input_path,
        "output_dir": job.output_dir,
        "source": job.source,
        "created_at": job.created_at,
        "started_at": job.started_at,
        "completed_at": job.completed_at,
        "duration_seconds": job.duration_seconds,
        "error": job.error,
        "result_summary": job.result_summary,
        "confidence": job.confidence,
        "kie_config": job.kie_config,
        "metadata": job.metadata,
        "document_id": job.document_id,
        "extraction_run_id": job.latest_extraction_run_id,
        "current_supervision_state": job.current_supervision_state.value,
        "initial_outcome_bucket": job.initial_outcome_bucket.value,
        "augmentation_eligible": job.augmentation_eligible,
    }


def _collect_results(job: Job) -> Dict[str, Any]:
    manager = _require_manager()
    return manager.job_store.get_job_results_payload(job.id)


@app.get("/")
async def root():
    return await health()


@app.get("/health")
async def health():
    manager = _require_manager()
    workers = manager.worker_pool.health_check()
    stats = manager.job_store.queue_stats()
    status = "healthy" if workers.get("alive", 0) > 0 else "degraded"
    return {"status": status, "workers": workers, "queue_stats": stats}


@app.post("/jobs", response_model=api_models.JobSubmitResponse)
async def submit_job(
    file: UploadFile = File(None),
    input_path: Optional[str] = Form(None),
    kie_template: Optional[str] = Form(None),
    kie_config: Optional[str] = Form(None),
    run_kie: bool = Form(False),
    webhook_url: Optional[str] = Form(None),
    metadata: Optional[str] = Form(None),
):
    manager = _require_manager()
    resolved_kie = _resolve_kie_config(kie_template, kie_config)
    if resolved_kie is None and run_kie:
        resolved_kie = {}
    actual_path = _resolve_input(file, input_path)
    output_dir = _make_output_dir(str(uuid.uuid4()))

    metadata_dict: Dict[str, Any] = {}
    if metadata:
        try:
            metadata_dict = json.loads(metadata)
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="metadata must be valid JSON")
        if not isinstance(metadata_dict, dict):
            raise HTTPException(
                status_code=400, detail="metadata must be a JSON object"
            )

    # Preserve human-readable source filename even when uploads are stored
    # as generated UUID paths under input/uploads.
    if file and file.filename and not metadata_dict.get("original_file_name"):
        metadata_dict["original_file_name"] = file.filename
    if input_path and not metadata_dict.get("original_file_name"):
        metadata_dict["original_file_name"] = Path(input_path).name
    if actual_path and not metadata_dict.get("stored_file_name"):
        metadata_dict["stored_file_name"] = actual_path.name

    try:
        job_id = manager.dispatcher.submit(
            input_path=str(actual_path),
            output_dir=output_dir,
            source="api",
            kie_config=resolved_kie,
            webhook_url=webhook_url,
            metadata=metadata_dict or None,
        )
    except QueueFullError:
        raise HTTPException(status_code=503, detail="Queue full. Please retry later.")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    job = manager.job_store.get_job(job_id)
    status = job.status.value if job else JobStatus.PENDING.value

    position = None
    estimated = None
    if job and job.status == JobStatus.PENDING:
        position = manager.job_store.get_queue_position(job_id)
        stats = manager.job_store.queue_stats()
        estimated = _estimate_wait_seconds(position, stats)

    # Broadcast job_created + queue_stats_updated to WebSocket clients
    await ws_manager.broadcast(
        {
            "event": "job_created",
            "job_id": job_id,
            "file_name": metadata_dict.get("original_file_name"),
            "input_path": str(actual_path),
            "status": status,
            "queue_position": position,
        }
    )
    stats_bcast = manager.job_store.queue_stats()
    await ws_manager.broadcast(
        {
            "event": "queue_stats_updated",
            "pending_count": stats_bcast.get("pending_count", 0),
            "processing_count": stats_bcast.get("processing_count", 0),
            "completed_count": stats_bcast.get("completed_count", 0),
        }
    )

    return api_models.JobSubmitResponse(
        job_id=job_id,
        status=status,
        queue_position=position,
        estimated_wait_seconds=estimated,
    )


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await ws_manager.connect(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(ws)


@app.get("/jobs/pending-review", response_model=list[api_models.JobStatusResponse])
async def pending_review(limit: int = 50, offset: int = 0):
    manager = _require_manager()
    jobs = manager.job_store.list_pending_review(limit=limit, offset=offset)
    return [_job_to_response(job) for job in jobs]


@app.get("/jobs/{job_id}", response_model=api_models.JobStatusResponse)
async def get_job(job_id: str):
    manager = _require_manager()
    job = manager.job_store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    payload = _job_to_response(job)
    if job.status == JobStatus.PENDING:
        position = manager.job_store.get_queue_position(job_id)
        stats = manager.job_store.queue_stats()
        payload["queue_position"] = position
        payload["estimated_wait_seconds"] = _estimate_wait_seconds(position, stats)

    return payload


@app.get("/jobs", response_model=list[api_models.JobStatusResponse])
async def list_jobs(
    status: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
):
    manager = _require_manager()
    status_enum = None
    if status:
        try:
            status_enum = JobStatus(status)
        except ValueError:
            try:
                status_enum = JobStatus(status.upper())
            except ValueError:
                raise HTTPException(status_code=400, detail=f"Invalid status: {status}")

    jobs = manager.job_store.list_jobs(status=status_enum, limit=limit, offset=offset)
    stats = manager.job_store.queue_stats()

    results = []
    for job in jobs:
        payload = _job_to_response(job)
        if job.status == JobStatus.PENDING:
            position = manager.job_store.get_queue_position(job.id)
            payload["queue_position"] = position
            payload["estimated_wait_seconds"] = _estimate_wait_seconds(position, stats)
        results.append(payload)
    return results


@app.get("/jobs/{job_id}/results", response_model=api_models.JobResultsResponse)
async def get_results(job_id: str):
    manager = _require_manager()
    job = manager.job_store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status not in (JobStatus.COMPLETED, JobStatus.COMPLETED_PARTIAL):
        raise HTTPException(
            status_code=400, detail=f"Job is {job.status.value}, not completed"
        )
    return _collect_results(job)


@app.get("/jobs/{job_id}/download/{filename}")
async def download_file(job_id: str, filename: str):
    manager = _require_manager()
    job = manager.job_store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    root = Path(job.output_dir).resolve()
    file_path = (root / filename).resolve()
    try:
        file_path.relative_to(root)
    except ValueError:
        raise HTTPException(status_code=404, detail="File not found")

    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail="File not found")

    return FileResponse(file_path)


@app.get("/jobs/{job_id}/source-file")
async def get_source_file(job_id: str):
    """Serve the original input file (PDF/image) for review side-by-side display."""
    manager = _require_manager()
    job = manager.job_store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    source = Path(job.input_path).resolve()
    if not source.exists() or not source.is_file():
        raise HTTPException(
            status_code=404,
            detail="Source file no longer available on disk",
        )

    return FileResponse(
        source,
        filename=source.name,
        media_type=_guess_media_type(source),
    )


def _guess_media_type(path: Path) -> str:
    """Return MIME type based on file extension."""
    ext = path.suffix.lower()
    return {
        ".pdf": "application/pdf",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".tiff": "image/tiff",
        ".tif": "image/tiff",
        ".bmp": "image/bmp",
        ".webp": "image/webp",
    }.get(ext, "application/octet-stream")


@app.get("/queue/stats", response_model=api_models.QueueStatsResponse)
async def get_queue_stats():
    manager = _require_manager()
    stats = manager.job_store.queue_stats()
    stats["queue_capacity"] = manager.queue_maxsize

    qsize = manager.dispatcher.queue_size
    if qsize >= 0 and manager.queue_maxsize > 0:
        stats["queue_utilization"] = qsize / manager.queue_maxsize
    else:
        stats["queue_utilization"] = None

    return stats


@app.patch("/jobs/{job_id}/review", response_model=api_models.ReviewResponse)
async def review_job(job_id: str, body: api_models.ReviewRequest):
    manager = _require_manager()
    job = manager.job_store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    if job.status not in (JobStatus.COMPLETED, JobStatus.COMPLETED_PARTIAL):
        raise HTTPException(
            status_code=400,
            detail=f"Job is {job.status.value}, must be COMPLETED or COMPLETED_PARTIAL",
        )

    if not job.latest_extraction_run_id:
        raise HTTPException(
            status_code=400,
            detail="No extraction lineage for this job (KIE did not run)",
        )

    was_corrected = body.corrected_key_info is not None
    try:
        event = manager.job_store.create_supervision_event(
            job_id=job_id,
            applied_state=(
                SupervisionState.HUMAN_CORRECTED
                if was_corrected
                else SupervisionState.HUMAN_APPROVED
            ),
            actor_type="human",
            actor_id=body.reviewer,
            correction_payload=body.corrected_key_info,
            reason_code="review_api",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    msg = "Correction saved" if was_corrected else "Approved as-is"
    return api_models.ReviewResponse(
        job_id=job_id,
        was_corrected=was_corrected,
        reviewed_at=event["created_at"],
        message=msg,
        current_supervision_state=event["current_supervision_state"],
        augmentation_eligible=event["augmentation_eligible"],
    )


@app.post(
    "/jobs/{job_id}/supervision-events",
    response_model=api_models.SupervisionEventResponse,
)
async def create_supervision_event(
    job_id: str,
    body: api_models.SupervisionEventRequest,
):
    manager = _require_manager()
    job = manager.job_store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status not in (JobStatus.COMPLETED, JobStatus.COMPLETED_PARTIAL):
        raise HTTPException(
            status_code=400,
            detail=f"Job is {job.status.value}, must be COMPLETED or COMPLETED_PARTIAL",
        )
    try:
        event = manager.job_store.create_supervision_event(
            job_id=job_id,
            applied_state=SupervisionState(body.applied_state),
            actor_type=body.actor.type,
            actor_id=body.actor.id,
            correction_payload=body.correction_payload,
            reason_code=body.reason_code,
            notes=body.notes,
            supersedes_event_id=body.supersedes_event_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return api_models.SupervisionEventResponse(**event)


@app.get(
    "/admin/datasets/status",
    response_model=api_models.AdminDatasetStatusResponse,
)
async def admin_datasets_status():
    manager = _require_manager()
    return manager.job_store.admin_dataset_status()


@app.post(
    "/datasets/raw/exports",
    response_model=api_models.RawExportSnapshotResponse,
)
async def create_raw_export(body: api_models.RawExportCreateRequest):
    manager = _require_manager()
    if body.format != "jsonl_bundle":
        raise HTTPException(status_code=400, detail="Only jsonl_bundle is supported")
    try:
        snapshot = manager.job_store.create_raw_export_snapshot(
            filters=body.filters.model_dump(),
            created_by=body.created_by,
            note=body.note,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return api_models.RawExportSnapshotResponse(**snapshot)


@app.get(
    "/datasets/raw/exports/{snapshot_id}",
    response_model=api_models.RawExportSnapshotResponse,
)
async def get_raw_export(snapshot_id: str):
    manager = _require_manager()
    snapshot = manager.job_store.get_raw_export_snapshot(snapshot_id)
    if not snapshot:
        raise HTTPException(status_code=404, detail="Snapshot not found")
    return api_models.RawExportSnapshotResponse(**snapshot)


@app.get("/datasets/raw/exports/{snapshot_id}/download")
async def download_raw_export(snapshot_id: str):
    manager = _require_manager()
    snapshot = manager.job_store.get_raw_export_snapshot(snapshot_id)
    if not snapshot:
        raise HTTPException(status_code=404, detail="Snapshot not found")
    if snapshot["status"] != "READY":
        raise HTTPException(status_code=409, detail="Snapshot not ready")
    bundle_path = manager.job_store.get_export_bundle_path(snapshot_id)
    if not bundle_path or not bundle_path.exists():
        raise HTTPException(status_code=404, detail="Snapshot bundle missing")
    return FileResponse(bundle_path, filename=bundle_path.name)


@app.get(
    "/datasets/augmented",
    response_model=list[api_models.AugmentedDatasetResponse],
)
async def list_augmented_datasets(
    dataset_role: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
):
    manager = _require_manager()
    return [
        api_models.AugmentedDatasetResponse(**item)
        for item in manager.job_store.list_augmented_datasets(
            dataset_role=dataset_role,
            limit=limit,
            offset=offset,
        )
    ]


@app.get(
    "/datasets/augmented/{dataset_version_id}",
    response_model=api_models.AugmentedDatasetResponse,
)
async def get_augmented_dataset(dataset_version_id: str):
    manager = _require_manager()
    dataset = manager.job_store.get_augmented_dataset(dataset_version_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return api_models.AugmentedDatasetResponse(**dataset)


@app.get("/datasets/augmented/{dataset_version_id}/download")
async def download_augmented_dataset(dataset_version_id: str):
    manager = _require_manager()
    dataset = manager.job_store.get_augmented_dataset(dataset_version_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    bundle_path = manager.job_store.get_augmented_bundle_path(dataset_version_id)
    if not bundle_path or not bundle_path.exists():
        raise HTTPException(status_code=404, detail="Dataset bundle missing")
    return FileResponse(bundle_path, filename=bundle_path.name)



@app.get("/config/presets")
async def list_presets():
    return list(ConfigLoader.PRESET_MAP.keys())


@app.get("/config/kie-templates")
async def list_templates():
    manager = _require_manager()
    return manager.job_store.list_kie_templates()


@app.get("/config/kie-templates/{name}")
async def get_template(name: str):
    manager = _require_manager()
    tmpl = manager.job_store.get_kie_template(name)
    if not tmpl:
        raise HTTPException(status_code=404, detail=f"KIE template '{name}' not found")
    return tmpl


@app.post("/config/kie-templates")
async def save_template(
    name: str = Form(...),
    description: str = Form(""),
    system_prompt: Optional[str] = Form(None),
    extraction_keys: str = Form("[]"),
    validation_rules: str = Form("{}"),
    regex_patterns: str = Form("{}"),
    regex_descriptions: str = Form("{}"),
    force_prompt: str = Form("{}"),
):
    manager = _require_manager()
    try:
        manager.job_store.save_kie_template(
            name=name,
            description=description,
            system_prompt=system_prompt,
            extraction_keys=json.loads(extraction_keys),
            validation_rules=json.loads(validation_rules),
            regex_patterns=json.loads(regex_patterns),
            regex_descriptions=json.loads(regex_descriptions),
            force_prompt=json.loads(force_prompt),
        )
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON in template fields")
    return {"status": "saved", "name": name}


@app.delete("/config/kie-templates/{name}")
async def delete_template(name: str):
    manager = _require_manager()
    deleted = manager.job_store.delete_kie_template(name)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"KIE template '{name}' not found")
    return {"status": "deleted", "name": name}
