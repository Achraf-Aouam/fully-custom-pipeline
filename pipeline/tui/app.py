from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

import httpx

try:
    import websockets
    import websockets.asyncio.client

    _HAS_WEBSOCKETS = True
except ImportError:
    _HAS_WEBSOCKETS = False

logger = logging.getLogger(__name__)
from textual import work
from textual.app import App, ComposeResult
from textual.containers import Container, Horizontal, Vertical
from textual.css.query import NoMatches
from textual.reactive import reactive
from textual.timer import Timer
from textual.widgets import (
    Button,
    Footer,
    Header,
    Input,
    Label,
    ProgressBar,
    RichLog,
    Static,
    Tab,
    Tabs,
)

from pipeline.tui.widgets.job_table import JobTable
from pipeline.tui.widgets.kie_preview import KiePreview
from pipeline.tui.widgets.kie_preset_screen import (
    KiePresetScreen,
    load_local_presets,
)
from pipeline.tui.widgets.kie_selector import KieSelector
from pipeline.tui.widgets.splash_screen import SplashScreen
from pipeline.tui.widgets.splash_screen_matrix import MatrixSplashScreen
from pipeline.tui.widgets.splash_screen_geometric import GeometricSplashScreen
from pipeline.tui.widgets.splash_screen_minimal import MinimalSplashScreen
from pipeline.tui.widgets.splash_screen_waveform import WaveformSplashScreen

# Splash screen randomizer with weighted probabilities:
# - MinimalSplashScreen: 40%
# - SplashScreen: 30%
# - MatrixSplashScreen, GeometricSplashScreen, WaveformSplashScreen: 10% each
import random


def get_random_splash_screen():
    """Return a random splash screen based on weighted probabilities."""
    rand = random.random()
    if rand < 0.40:
        return MinimalSplashScreen
    elif rand < 0.70:  # 0.40 + 0.30
        return SplashScreen
    elif rand < 0.80:  # 0.70 + 0.10
        return MatrixSplashScreen
    elif rand < 0.90:  # 0.80 + 0.10
        return GeometricSplashScreen
    else:
        return WaveformSplashScreen


ACTIVE_SPLASH_SCREEN = get_random_splash_screen()

DEFAULT_API_URL = "http://localhost:8000"
SUPPORTED_EXTS = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}

TERMINAL_STATUSES = {
    "COMPLETED",
    "COMPLETED_PARTIAL",
    "FAILED",
    "INTERRUPTED",
    "TIMED_OUT",
}

PROCESSING_STATUSES = {"PROCESSING", "KIE_RUNNING"}
RESULT_FETCH_RETRIES = 3
RESULT_FETCH_INITIAL_DELAY_SECONDS = 0.05

_SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


def collect_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix.lower() in SUPPORTED_EXTS else []
    if path.is_dir():
        return [
            p
            for p in path.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
        ]
    return []


class AnimatedSpinner(Static):
    """A tiny braille-spinner widget that animates while visible."""

    _frame: reactive[int] = reactive(0)

    def on_mount(self) -> None:
        self.display = False
        self._timer = self.set_interval(0.15, self._tick, pause=True)

    def start(self) -> None:
        self.display = True
        self._timer.resume()

    def stop(self) -> None:
        self.display = False
        self._timer.pause()

    def _tick(self) -> None:
        self._frame = (self._frame + 1) % len(_SPINNER_FRAMES)

    def watch__frame(self, value: int) -> None:
        self.update(_SPINNER_FRAMES[value])


class ApiClient:
    def __init__(
        self,
        base_url: str,
        client: Optional[httpx.AsyncClient] = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url
        self.client = client or httpx.AsyncClient(base_url=base_url, timeout=timeout)

    async def close(self) -> None:
        await self.client.aclose()

    async def health(self) -> Dict[str, Any]:
        resp = await self.client.get("/health")
        resp.raise_for_status()
        return resp.json()

    async def list_jobs(
        self, status: Optional[str] = None, limit: int = 50, offset: int = 0
    ) -> list[Dict[str, Any]]:
        params: Dict[str, Any] = {"limit": limit, "offset": offset}
        if status:
            params["status"] = status
        resp = await self.client.get("/jobs", params=params)
        resp.raise_for_status()
        return resp.json()

    async def get_job(self, job_id: str) -> Dict[str, Any]:
        resp = await self.client.get(f"/jobs/{job_id}")
        resp.raise_for_status()
        return resp.json()

    async def submit_job(
        self,
        file_path: Path,
        kie_template: Optional[str],
        kie_config: Optional[Dict[str, Any]],
        webhook_url: Optional[str],
    ) -> Dict[str, Any]:
        data: Dict[str, Any] = {}
        if kie_template:
            data["kie_template"] = kie_template
        if kie_config:
            data["kie_config"] = json.dumps(kie_config)
        if webhook_url:
            data["webhook_url"] = webhook_url

        with file_path.open("rb") as handle:
            files = {"file": (file_path.name, handle, "application/octet-stream")}
            resp = await self.client.post("/jobs", data=data, files=files)
            resp.raise_for_status()
            return resp.json()

    async def list_templates(self) -> list[Dict[str, Any]]:
        resp = await self.client.get("/config/kie-templates")
        resp.raise_for_status()
        return resp.json()

    async def save_template(self, template_data: Dict[str, Any]) -> Dict[str, Any]:
        data: Dict[str, Any] = {}
        for k, v in template_data.items():
            data[k] = json.dumps(v) if isinstance(v, (dict, list)) else v
        resp = await self.client.post("/config/kie-templates", data=data)
        resp.raise_for_status()
        return resp.json()

    async def get_results(self, job_id: str) -> Dict[str, Any]:
        resp = await self.client.get(f"/jobs/{job_id}/results")
        resp.raise_for_status()
        return resp.json()


class PipelineTUI(App):
    TITLE = "MD-KIE Pipeline"
    SUB_TITLE = "Document Intelligence"

    JOBS_TAB_SESSION = "jobs-tab-session"
    JOBS_TAB_ALL = "jobs-tab-all"

    # ── Rich dark-theme stylesheet ────────────────────────────────────
    CSS = """
    /* ── Global palette ─────────────────────────────────────────── */
    $bg-deep:      #0d1117;
    $bg-surface:   #161b22;
    $bg-panel:     #1c2129;
    $bg-elevated:  #21262d;
    $border-muted: #30363d;
    $border-accent:#58a6ff;
    $accent-cyan:  #58a6ff;
    $accent-green: #3fb950;
    $accent-amber: #d29922;
    $accent-red:   #f85149;
    $text-primary: #e6edf3;
    $text-muted:   #8b949e;
    $text-dim:     #484f58;

    Screen {
        background: $bg-deep;
        color: $text-primary;
    }

    Header {
        background: $bg-surface;
        color: $accent-cyan;
        text-style: bold;
        dock: top;
    }

    Footer {
        background: $bg-surface;
        color: $text-muted;
    }

    /* ── Root layout ────────────────────────────────────────────── */
    #root {
        layout: vertical;
        height: 1fr;
    }

    #body {
        layout: horizontal;
        height: 1fr;
    }

    /* ── Sidebar ────────────────────────────────────────────────── */
    #sidebar {
        width: 30;
        background: $bg-panel;
        border: round $border-muted;
        padding: 1 1 0 1;
    }

    #sidebar-title {
        text-style: bold;
        color: $accent-cyan;
        padding-bottom: 1;
    }

    #kie-select {
        margin-bottom: 1;
    }

    #add-preset-btn {
        width: 100%;
        height: 3;
        margin-bottom: 1;
        background: $bg-elevated;
        color: $accent-green;
        text-style: bold;
        border: round $border-muted;
    }

    #add-preset-btn:hover {
        background: #30363d;
        color: #56d364;
    }

    #preset-help {
        margin-top: 0;
        color: $text-dim;
    }

    #ws-badge {
        margin-top: 1;
        color: $text-dim;
        text-align: center;
    }

    /* ── Main panel ─────────────────────────────────────────────── */
    #main {
        padding: 1 1 0 1;
        width: 1fr;
        layout: vertical;
    }

    /* ── Status row ─────────────────────────────────────────────── */
    #status-row {
        height: 1;
        layout: horizontal;
        margin-bottom: 0;
    }

    #spinner {
        width: 3;
        color: $accent-cyan;
    }

    #status-label {
        width: 1fr;
        color: $text-muted;
    }

    .status-ok {
        color: $accent-green;
        text-style: bold;
    }

    .status-warn {
        color: $accent-amber;
        text-style: bold;
    }

    .status-error {
        color: $accent-red;
        text-style: bold;
    }

    /* ── Progress ───────────────────────────────────────────────── */
    #progress-bar {
        height: 1;
        margin-bottom: 1;
        color: $accent-cyan;
    }

    ProgressBar Bar > .bar--bar {
        color: $accent-cyan;
    }

    ProgressBar Bar > .bar--complete {
        color: $accent-green;
    }

    /* ── Tabs ───────────────────────────────────────────────────── */
    #jobs-tabs {
        margin-bottom: 0;
        background: $bg-panel;
    }

    Tabs > TabPane {
        padding: 0;
    }

    Tab {
        color: $text-muted;
        background: $bg-surface;
        padding: 0 2;
    }

    Tab:hover {
        background: $bg-elevated;
        color: $text-primary;
    }

    Tab.-active {
        color: $accent-cyan;
        text-style: bold;
        background: $bg-panel;
    }

    Underline > .underline--bar {
        color: $accent-cyan;
    }

    /* ── Job Table ──────────────────────────────────────────────── */
    #jobs-table {
        height: 1fr;
        margin-bottom: 0;
        background: $bg-panel;
        border: round $border-muted;
    }

    DataTable {
        background: $bg-panel;
    }

    DataTable > .datatable--header {
        background: $bg-elevated;
        color: $accent-cyan;
        text-style: bold;
    }

    DataTable > .datatable--cursor {
        background: #1f6feb33;
        color: $text-primary;
    }

    DataTable > .datatable--hover {
        background: #1f6feb22;
    }

    DataTable > .datatable--even-row {
        background: $bg-surface;
    }

    DataTable > .datatable--odd-row {
        background: $bg-panel;
    }

    /* ── KIE Preview ───────────────────────────────────────────── */
    #kie-preview {
        height: 1fr;
        border: round $border-muted;
        background: $bg-panel;
        padding: 1;
        margin-top: 1;
        overflow-y: auto;
        overflow-x: auto;
    }

    /* ── Input bar ─────────────────────────────────────────────── */
    #input-bar {
        height: 3;
        padding: 0 1;
        background: $bg-surface;
        border: none;
        margin-top: 1;
    }

    #path-label {
        width: 7;
        content-align: center middle;
        color: $accent-cyan;
        text-style: bold;
    }

    #input {
        width: 1fr;
        height: 3;
        margin-right: 1;
        background: $bg-panel;
        color: $text-primary;
        border: round $border-muted;
        padding: 0 1;
    }

    #input:focus {
        border: round $accent-cyan;
    }

    #submit-btn {
        width: 14;
        height: 3;
        background: $accent-cyan;
        color: $bg-deep;
        text-style: bold;
        border: round $accent-cyan;
    }

    #submit-btn:hover {
        background: #79c0ff;
    }

    /* ── Log bar ────────────────────────────────────────────────── */
    #log {
        height: 3;
        min-height: 3;
        border: round $border-muted;
        padding: 0 1;
        color: $text-dim;
        background: $bg-surface;
        margin-top: 1;
    }
    """

    BINDINGS = [("ctrl+q", "quit", "Quit")]

    def __init__(
        self,
        api_url: Optional[str] = None,
        api_client: Optional[ApiClient] = None,
        disable_splash: Optional[bool] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        url = api_url or os.getenv("PIPELINE_API_URL", DEFAULT_API_URL)
        self.api = api_client or ApiClient(url)
        self._api_url = url
        self._disable_splash = (
            disable_splash
            if disable_splash is not None
            else os.getenv("PIPELINE_TUI_DISABLE_SPLASH", "0") == "1"
        )
        self._status_message = "Starting"
        self._progress_timer: Optional[Timer] = None
        self._active_job_id: Optional[str] = None
        self._ws_stop = asyncio.Event()
        self._ws_connected = False

    @property
    def status_message(self) -> str:
        return self._status_message

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Container(id="root"):
            with Horizontal(id="body"):
                with Vertical(id="sidebar"):
                    yield Static("⚙  KIE Template", id="sidebar-title")
                    yield KieSelector(id="kie-select")
                    yield Button("➕ Add Preset", id="add-preset-btn")
                    yield Label(
                        "Preset needs server restart",
                        id="preset-help",
                    )
                    yield Static("● disconnected", id="ws-badge")
                with Vertical(id="main"):
                    with Horizontal(id="status-row"):
                        yield AnimatedSpinner("⠋", id="spinner")
                        yield Label("Starting", id="status-label")
                    yield ProgressBar(total=100, show_eta=False, id="progress-bar")
                    yield Tabs(
                        Tab("⚡ This Session", id=self.JOBS_TAB_SESSION),
                        Tab("📋 All Jobs", id=self.JOBS_TAB_ALL),
                        id="jobs-tabs",
                        active=self.JOBS_TAB_SESSION,
                    )
                    yield JobTable(id="jobs-table")
                    yield KiePreview(id="kie-preview")
                    with Horizontal(id="input-bar"):
                        yield Label("Path ›", id="path-label")
                        yield Input(
                            placeholder="Enter file path or directory…",
                            id="input",
                        )
                        yield Button("▶ Submit", id="submit-btn")
                    yield RichLog(id="log", markup=True, wrap=True)
        yield Footer()

    async def on_mount(self) -> None:
        # Skip the splash in headless/test mode so interactions remain deterministic.
        if not self.is_headless and not self._disable_splash:
            # Show splash screen first (change ACTIVE_SPLASH_SCREEN above to switch styles)
            self.push_screen(ACTIVE_SPLASH_SCREEN())
        # Initialize app in background.
        self.call_later(self._initialize_app)

    async def _initialize_app(self) -> None:
        """Initialize the app after splash screen displays."""
        await self._check_api()
        await self._load_templates()
        if _HAS_WEBSOCKETS:
            self._start_ws_listener()

    async def on_shutdown(self) -> None:
        self._ws_stop.set()
        await self.api.close()

    # ── WebSocket listener ────────────────────────────────────────

    @work(exclusive=True, group="ws_listener")
    async def _start_ws_listener(self) -> None:
        """Background task: listen for WebSocket events from the API server."""
        ws_url = self._api_url.replace("http://", "ws://").replace("https://", "wss://")
        ws_url = ws_url.rstrip("/") + "/ws"
        backoff = 1.0
        max_backoff = 30.0

        while not self._ws_stop.is_set():
            try:
                async with websockets.asyncio.client.connect(ws_url) as ws:
                    self._ws_connected = True
                    self._update_ws_badge()
                    backoff = 1.0
                    logger.info("TUI WebSocket connected to %s", ws_url)
                    self.log_message("[green]⬤ WebSocket connected[/green]")
                    while not self._ws_stop.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
                        except asyncio.TimeoutError:
                            continue
                        try:
                            message = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        await self._handle_ws_event(message)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                self._ws_connected = False
                self._update_ws_badge()
                if self._ws_stop.is_set():
                    break
                logger.debug(
                    "TUI WebSocket error: %s, reconnecting in %.0fs", exc, backoff
                )
                try:
                    await asyncio.wait_for(self._ws_stop.wait(), timeout=backoff)
                    break  # stop was set during wait
                except asyncio.TimeoutError:
                    pass
                backoff = min(backoff * 2, max_backoff)

        self._ws_connected = False
        self._update_ws_badge()

    def _update_ws_badge(self) -> None:
        try:
            badge = self.query_one("#ws-badge", Static)
            if self._ws_connected:
                badge.update("[green]⬤[/green] connected")
            else:
                badge.update("[dim]⭘ disconnected[/dim]")
        except Exception:
            pass

    async def _handle_ws_event(self, message: Dict[str, Any]) -> None:
        """Process a WebSocket event pushed by the server."""
        event = message.get("event")
        if event in ("job_status_changed", "job_created"):
            # Refresh the job table on job-level mutations.
            try:
                table = self.query_one(JobTable)
                await table.refresh_data()
            except Exception:
                pass

        if event == "job_status_changed":
            job_id = message.get("job_id")
            status = message.get("status", "")
            if isinstance(job_id, str) and job_id == self._active_job_id:
                await self._refresh_selected_job(job_id)
            display_job_id = job_id if isinstance(job_id, str) else ""
            self.log_message(f"[cyan]⚡[/cyan] {display_job_id[:8]}… → {status}")

        elif event == "job_created":
            job_id = message.get("job_id", "")
            file_name = message.get("file_name") or message.get("input_path", "")
            self.log_message(f"[cyan]⚡[/cyan] new job {job_id[:8]}… ({file_name})")

        elif event == "queue_stats_updated":
            pass  # intentionally ignored to avoid duplicate /jobs fetches

    # ── UI event handlers ─────────────────────────────────────────

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "submit-btn":
            self._submit_from_input()
        elif event.button.id == "add-preset-btn":
            self.push_screen(KiePresetScreen(on_saved=self._on_preset_saved))

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self._submit_from_input()

    def on_tabs_tab_activated(self, event: Tabs.TabActivated) -> None:
        if event.tabs.id != "jobs-tabs":
            return
        mode = "session"
        if event.tab.id == self.JOBS_TAB_ALL:
            mode = "all"
        self._set_jobs_table_mode(mode)

    def _set_jobs_table_mode(self, mode: str) -> None:
        try:
            table = self.query_one(JobTable)
        except NoMatches:
            # Tab activation can land before the table finishes mounting in
            # headless tests or during startup. Retry on the next refresh.
            self.call_after_refresh(self._set_jobs_table_mode, mode)
            return

        table.set_view_mode(mode)
        self.run_worker(table.refresh_data(), exclusive=True, group="jobs_table_refresh")

    def _submit_from_input(self) -> None:
        input_widget = self.query_one("#input", Input)
        raw_path = input_widget.value.strip()
        input_widget.value = ""
        if not raw_path:
            self._set_status("Enter a file or directory", level="warn")
            return
        self.submit_path(raw_path)

    def log_message(self, message: str) -> None:
        log = self.query_one("#log", RichLog)
        log.write(message)

    # ── API helpers ───────────────────────────────────────────────

    async def _check_api(self) -> None:
        try:
            health = await self.api.health()
        except Exception as exc:
            self._set_status(f"API unavailable: {exc}", level="error")
            self.log_message(f"[red]✖ API unavailable:[/red] {exc}")
            return

        status = health.get("status", "unknown")
        if status == "healthy":
            self._set_status("Ready", level="ok")
        else:
            self._set_status(f"API status: {status}", level="warn")

    async def _load_templates(self) -> None:
        selector = self.query_one(KieSelector)
        try:
            templates = await self.api.list_templates()
        except Exception as exc:
            selector.set_templates([], local_presets=load_local_presets())
            self.log_message(f"[red]✖ Template load failed:[/red] {exc}")
            return
        selector.set_templates(templates, local_presets=load_local_presets())

    def _on_preset_saved(self) -> None:
        """Called after a KIE preset is saved (DB or local). Reload selector."""
        self.log_message("[green]✔ KIE preset saved[/green]")
        self.run_worker(self._load_templates(), exclusive=True)

    # ── Status and progress ───────────────────────────────────────

    def _set_status(self, message: str, level: str = "info") -> None:
        self._status_message = message
        label = self.query_one("#status-label", Label)
        # Add prefix icons for visual flair
        if level == "ok":
            label.update(f"✔ {message}")
        elif level == "warn":
            label.update(f"⚠ {message}")
        elif level == "error":
            label.update(f"✖ {message}")
        else:
            label.update(message)
        label.remove_class("status-ok", "status-warn", "status-error")
        if level == "ok":
            label.add_class("status-ok")
        elif level == "warn":
            label.add_class("status-warn")
        elif level == "error":
            label.add_class("status-error")

        # Show/hide spinner
        try:
            spinner = self.query_one("#spinner", AnimatedSpinner)
            if level == "warn":
                spinner.start()
            else:
                spinner.stop()
        except Exception:
            pass

    def _set_progress(self, value: int) -> None:
        bar = self.query_one("#progress-bar", ProgressBar)
        bar.total = 100
        bar.progress = max(0, min(value, bar.total))

    def _start_progress_pulse(self) -> None:
        if self._progress_timer is not None:
            return
        self._set_progress(0)
        self._progress_timer = self.set_interval(0.1, self._pulse_progress)

    def _stop_progress_pulse(self) -> None:
        if self._progress_timer is None:
            return
        self._progress_timer.stop()
        self._progress_timer = None

    def _pulse_progress(self) -> None:
        bar = self.query_one("#progress-bar", ProgressBar)
        if bar.total <= 0:
            bar.total = 100
        if bar.progress >= bar.total:
            bar.progress = 0
        bar.advance(1)

    def _update_progress(self, job: Dict[str, Any]) -> None:
        status = job.get("status") or "UNKNOWN"
        if status == "PENDING":
            queue_pos = job.get("queue_position")
            eta = job.get("estimated_wait_seconds")
            message = f"PENDING"
            if queue_pos:
                message += f" │ queue {queue_pos}"
            if eta is not None:
                message += f" │ eta {eta:.1f}s"
            self._set_status(message, level="warn")
            self._stop_progress_pulse()
            self._set_progress(0)
            return

        if status in PROCESSING_STATUSES:
            self._set_status(status, level="warn")
            self._start_progress_pulse()
            return

        self._stop_progress_pulse()
        if status in ("COMPLETED", "COMPLETED_PARTIAL"):
            self._set_progress(100)
            self._set_status(status, level="ok")
            return

        error = job.get("error")
        message = status
        if error:
            message = f"{status}: {error}"
        self._set_progress(100)
        self._set_status(message, level="error")

    # ── Job submission ────────────────────────────────────────────

    @work
    async def submit_path(self, raw_path: str) -> None:
        await self._submit_path(raw_path)

    async def _submit_path(self, raw_path: str) -> None:
        path = Path(raw_path).expanduser()
        if not path.exists():
            self._set_status(f"Path not found: {path}", level="error")
            return

        files = collect_files(path)
        if not files:
            self._set_status("No supported files found", level="warn")
            return

        files = sorted(files)
        self._set_status(f"Submitting {len(files)} file(s)…", level="warn")
        for file_path in files:
            await self._submit_file(file_path)

    async def _submit_file(self, file_path: Path) -> None:
        selector = self.query_one(KieSelector)
        selected = selector.value
        kie_template = None
        kie_config = None

        if selected and str(selected).startswith("__local__:"):
            # Local preset: resolve and send as inline kie_config
            local_name = str(selected)[len("__local__:") :]
            for preset in load_local_presets():
                if preset.get("name") == local_name:
                    kie_config = {
                        k: preset.get(k)
                        for k in (
                            "system_prompt",
                            "extraction_keys",
                            "validation_rules",
                            "regex_patterns",
                            "regex_descriptions",
                            "force_prompt",
                        )
                        if preset.get(k) is not None
                    }
                    break
            if kie_config is None:
                self.log_message(
                    f"[yellow]⚠ Local preset '{local_name}' not found, "
                    f"submitting without KIE config[/yellow]"
                )
        elif selected and selected != "__custom__":
            kie_template = str(selected)
        elif selected == "__custom__":
            self.log_message("[yellow]⚠ Custom KIE config not implemented[/yellow]")

        try:
            resp = await self.api.submit_job(
                file_path=file_path,
                kie_template=kie_template,
                kie_config=kie_config,
                webhook_url=None,
            )
        except Exception as exc:
            self._set_status(
                f"Submit failed for {file_path.name}: {exc}", level="error"
            )
            self.log_message(f"[red]✖ Submit failed:[/red] {file_path} -> {exc}")
            return

        job_id = resp.get("job_id")
        if job_id:
            table = self.query_one(JobTable)
            pending = dict(resp)
            pending["input_path"] = str(file_path)
            pending["file_name"] = file_path.name
            table.add_pending_job(pending)
            queue_pos = resp.get("queue_position")
            message = f"Submitted {file_path.name} → {job_id}"
            if queue_pos:
                message += f" (queue {queue_pos})"
            self._set_status(message, level="ok")
            self.log_message(message)
        else:
            self._set_status(f"Submitted {file_path.name}", level="ok")
            self.log_message(f"Submitted {file_path}")

    # ── Job detail / preview ──────────────────────────────────────

    async def handle_job_selected(self, job_id: str) -> None:
        self._active_job_id = job_id
        await self._refresh_selected_job(job_id)

    async def _get_results_with_retry(self, job_id: str) -> Dict[str, Any]:
        delay = RESULT_FETCH_INITIAL_DELAY_SECONDS
        last_error: Optional[Exception] = None

        for attempt in range(RESULT_FETCH_RETRIES + 1):
            try:
                return await self.api.get_results(job_id)
            except Exception as exc:
                last_error = exc
                if attempt >= RESULT_FETCH_RETRIES:
                    break
                await asyncio.sleep(delay)
                delay *= 2

        if last_error is None:
            raise RuntimeError(f"Failed to load results for {job_id}")
        raise last_error

    async def _refresh_selected_job(self, job_id: str) -> None:
        try:
            job = await self.api.get_job(job_id)
        except Exception as exc:
            self._set_status(f"Failed to load job {job_id}: {exc}", level="error")
            self.log_message(f"[red]✖ Job load failed:[/red] {job_id} -> {exc}")
            return

        self._update_progress(job)
        status = job.get("status")

        if status in ("COMPLETED", "COMPLETED_PARTIAL"):
            try:
                results = await self._get_results_with_retry(job_id)
            except Exception as exc:
                self._set_status(
                    f"Failed to load results for {job_id}: {exc}", level="error"
                )
                self.log_message(f"[red]✖ Results load failed:[/red] {job_id} -> {exc}")
                return
            if job_id != self._active_job_id:
                return
            self.query_one(KiePreview).load_results(results)
            return

        preview = self.query_one(KiePreview)
        preview.show_message(f"Job {job_id} is {status or 'UNKNOWN'}")


def main() -> None:
    PipelineTUI().run()


if __name__ == "__main__":
    main()
