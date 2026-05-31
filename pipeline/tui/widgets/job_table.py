from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, TYPE_CHECKING

from rich.text import Text
from textual.widgets import DataTable

if TYPE_CHECKING:
    from pipeline.tui.app import PipelineTUI

# Status → (emoji, color)
_STATUS_DISPLAY = {
    "COMPLETED":        ("✅", "green"),
    "COMPLETED_PARTIAL":("⚠ ", "orange3"),
    "PENDING":          ("⏳", "yellow"),
    "PROCESSING":       ("⚙ ", "cyan"),
    "KIE_RUNNING":      ("🔮", "bright_cyan"),
    "FAILED":           ("❌", "red"),
    "TIMED_OUT":        ("❌", "red"),
    "INTERRUPTED":      ("❌", "red"),
    "UNKNOWN":          ("? ", "grey70"),
}


class JobTable(DataTable):
    STATUS_STYLES = {
        "COMPLETED": "green",
        "COMPLETED_PARTIAL": "orange3",
        "PENDING": "yellow",
        "PROCESSING": "cyan",
        "KIE_RUNNING": "bright_cyan",
        "FAILED": "red",
        "TIMED_OUT": "red",
        "INTERRUPTED": "red",
        "UNKNOWN": "grey70",
    }

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.cursor_type = "row"
        self.zebra_stripes = True
        self._view_mode = "session"
        self._session_job_ids: set[str] = set()
        self._pending_jobs: Dict[str, Dict[str, Any]] = {}
        self._latest_jobs: list[Dict[str, Any]] = []

    async def on_mount(self) -> None:
        self.add_columns("File", "Status", "Queue", "Started", "Duration", "Output")
        await self.refresh_data()

    async def refresh_data(self) -> None:
        app = self.app
        if not hasattr(app, "api"):
            return
        try:
            jobs = await app.api.list_jobs(limit=100)
        except Exception as exc:
            if hasattr(app, "log_message"):
                app.log_message(f"[red]✖ Job list failed:[/red] {exc}")
            return

        self._latest_jobs = jobs
        self._render_current_view()

    def add_pending_job(self, job: Dict[str, Any]) -> None:
        job_id = job.get("job_id")
        if not job_id:
            return
        job_id_str = str(job_id)
        self._session_job_ids.add(job_id_str)
        self._pending_jobs[job_id_str] = job
        self._render_current_view()

    def set_view_mode(self, mode: str) -> None:
        if mode not in {"session", "all"}:
            raise ValueError(f"Invalid view mode: {mode}")
        if self._view_mode == mode:
            return
        self._view_mode = mode
        self._render_current_view()

    def _merged_jobs(self) -> list[Dict[str, Any]]:
        jobs_by_id = {
            str(job.get("job_id")): job
            for job in self._latest_jobs
            if job.get("job_id")
        }
        merged = list(self._latest_jobs)
        to_drop = []
        for job_id, pending in self._pending_jobs.items():
            if job_id in jobs_by_id:
                to_drop.append(job_id)
                continue
            merged.insert(0, pending)
        for job_id in to_drop:
            self._pending_jobs.pop(job_id, None)
        return merged

    def _visible_jobs(self) -> list[Dict[str, Any]]:
        jobs = self._merged_jobs()
        if self._view_mode == "all":
            return jobs
        return [
            job
            for job in jobs
            if str(job.get("job_id")) in self._session_job_ids
        ]

    def _render_current_view(self) -> None:
        self._render_rows(self._visible_jobs())

    def _render_rows(self, jobs: list[Dict[str, Any]]) -> None:
        self.clear()
        for job in jobs:
            job_id = job.get("job_id")
            if not job_id:
                continue
            file_name = self._job_file_name(job, job_id)
            raw_status = str(job.get("status") or "UNKNOWN")
            status_key = raw_status.strip().upper().replace(" ", "_")
            emoji, status_style = _STATUS_DISPLAY.get(
                status_key, _STATUS_DISPLAY["UNKNOWN"]
            )
            display_status = raw_status.replace("_", " ")
            status = Text(f"{emoji} {display_status}", style=status_style)
            queue_pos = job.get("queue_position")
            started = job.get("started_at") or "—"
            duration = job.get("duration_seconds")
            output_dir = job.get("output_dir") or "—"

            duration_text = "—"
            if isinstance(duration, (int, float)):
                duration_text = f"{duration:.1f}s"

            self.add_row(
                file_name,
                status,
                str(queue_pos) if queue_pos is not None else "—",
                str(started),
                duration_text,
                str(output_dir),
                key=str(job_id),
            )

    def _job_file_name(self, job: Dict[str, Any], job_id: str) -> str:
        file_name = job.get("file_name")
        if file_name:
            return str(file_name)
        metadata = job.get("metadata")
        if isinstance(metadata, dict):
            meta_name = metadata.get("original_file_name") or metadata.get("file_name")
            if meta_name:
                return str(meta_name)
        input_path = job.get("input_path")
        if input_path:
            try:
                return Path(str(input_path)).name
            except Exception:
                return str(input_path)
        return str(job_id)

    async def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        job_id = str(event.row_key.value)
        app = self.app
        if hasattr(app, "handle_job_selected"):
            await app.handle_job_selected(job_id)

    async def on_data_table_row_activated(self, event: DataTable.RowActivated) -> None:
        job_id = str(event.row_key.value)
        app = self.app
        if hasattr(app, "handle_job_selected"):
            await app.handle_job_selected(job_id)
