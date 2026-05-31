import asyncio
import json

import httpx
from rich.text import Text
from textual.widgets import Button, Input, RadioSet, Tabs, TextArea

from pipeline.tui.app import ApiClient, PipelineTUI
from pipeline.tui.widgets.job_table import JobTable
from pipeline.tui.widgets.kie_preview import KiePreview
from pipeline.tui.widgets.kie_preset_screen import (
    KiePresetScreen,
    load_local_presets,
    save_local_preset,
    LOCAL_PRESETS_PATH,
)
from pipeline.tui.widgets.kie_selector import KieSelector


def _build_app(handler):
    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport, base_url="http://test")
    api = ApiClient("http://test", client=client)
    return PipelineTUI(api_url="http://test", api_client=api)


async def _activate_jobs_tab(app: PipelineTUI, pilot, tab_id: str) -> None:
    tabs = app.query_one("#jobs-tabs", Tabs)
    tabs.active = tab_id
    await pilot.pause()


def test_quit_binding_is_ctrl_q():
    assert ("ctrl+q", "quit", "Quit") in PipelineTUI.BINDINGS
    assert not any(binding[0] == "q" for binding in PipelineTUI.BINDINGS)


def test_tui_startup_api_available():
    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/config/kie-templates":
            return httpx.Response(200, json=[{"name": "invoice"}])
        if request.url.path == "/jobs":
            return httpx.Response(200, json=[])
        return httpx.Response(404, json={"detail": "not found"})

    async def run_test():
        app = _build_app(handler)
        async with app.run_test() as pilot:
            await pilot.pause()
            assert "Ready" in app.status_message

    asyncio.run(run_test())


def test_tui_startup_api_unavailable():
    def handler(request):
        if request.url.path == "/health":
            raise httpx.ConnectError("boom", request=request)
        if request.url.path == "/config/kie-templates":
            return httpx.Response(200, json=[])
        if request.url.path == "/jobs":
            return httpx.Response(200, json=[])
        return httpx.Response(404, json={"detail": "not found"})

    async def run_test():
        app = _build_app(handler)
        async with app.run_test() as pilot:
            await pilot.pause()
            assert "API unavailable" in app.status_message

    asyncio.run(run_test())


def test_submit_file_path_triggers_api_call(tmp_path):
    calls = {"posts": 0, "has_template": False}

    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/config/kie-templates":
            return httpx.Response(200, json=[{"name": "invoice"}])
        if request.url.path == "/jobs" and request.method == "POST":
            calls["posts"] += 1
            content = request.content or b""
            if b"kie_template" in content:
                calls["has_template"] = True
            return httpx.Response(200, json={"job_id": "job-1", "status": "PENDING"})
        if request.url.path == "/jobs":
            return httpx.Response(200, json=[])
        return httpx.Response(404, json={"detail": "not found"})

    file_path = tmp_path / "doc.pdf"
    file_path.write_text("data", encoding="utf-8")

    async def run_test():
        app = _build_app(handler)
        async with app.run_test() as pilot:
            await pilot.pause()
            selector = app.query_one(KieSelector)
            selector.value = "invoice"
            await app._submit_path(str(file_path))
            assert calls["posts"] == 1
            assert calls["has_template"] is True

    asyncio.run(run_test())


def test_submit_directory_path_triggers_multiple_api_calls(tmp_path):
    calls = {"posts": 0}

    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/config/kie-templates":
            return httpx.Response(200, json=[{"name": "invoice"}])
        if request.url.path == "/jobs" and request.method == "POST":
            calls["posts"] += 1
            return httpx.Response(
                200, json={"job_id": f"job-{calls['posts']}", "status": "PENDING"}
            )
        if request.url.path == "/jobs":
            return httpx.Response(200, json=[])
        return httpx.Response(404, json={"detail": "not found"})

    (tmp_path / "a.pdf").write_text("data", encoding="utf-8")
    (tmp_path / "b.jpg").write_text("data", encoding="utf-8")
    (tmp_path / "skip.txt").write_text("data", encoding="utf-8")

    async def run_test():
        app = _build_app(handler)
        async with app.run_test() as pilot:
            await pilot.pause()
            await app._submit_path(str(tmp_path))
            assert calls["posts"] == 2

    asyncio.run(run_test())


def test_job_list_initial_load_renders_rows():
    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/config/kie-templates":
            return httpx.Response(200, json=[])
        if request.url.path == "/jobs":
            return httpx.Response(
                200,
                json=[
                    {"job_id": "job-1", "status": "PENDING"},
                    {"job_id": "job-2", "status": "COMPLETED"},
                ],
            )
        return httpx.Response(404, json={"detail": "not found"})

    async def run_test():
        app = _build_app(handler)
        async with app.run_test() as pilot:
            await pilot.pause()
            await _activate_jobs_tab(app, pilot, PipelineTUI.JOBS_TAB_ALL)
            table = app.query_one(JobTable)
            assert table.row_count == 2

    asyncio.run(run_test())


def test_default_tab_is_session_and_hides_preexisting_jobs():
    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/config/kie-templates":
            return httpx.Response(200, json=[])
        if request.url.path == "/jobs":
            return httpx.Response(
                200,
                json=[
                    {"job_id": "job-1", "status": "PENDING"},
                    {"job_id": "job-2", "status": "COMPLETED"},
                ],
            )
        return httpx.Response(404, json={"detail": "not found"})

    async def run_test():
        app = _build_app(handler)
        async with app.run_test() as pilot:
            await pilot.pause()
            table = app.query_one(JobTable)
            assert table.row_count == 0

    asyncio.run(run_test())


def test_submitted_job_appears_in_session_tab(tmp_path):
    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/config/kie-templates":
            return httpx.Response(200, json=[])
        if request.url.path == "/jobs" and request.method == "POST":
            return httpx.Response(200, json={"job_id": "job-1", "status": "PENDING"})
        if request.url.path == "/jobs":
            return httpx.Response(200, json=[])
        return httpx.Response(404, json={"detail": "not found"})

    file_path = tmp_path / "session.pdf"
    file_path.write_text("data", encoding="utf-8")

    async def run_test():
        app = _build_app(handler)
        async with app.run_test() as pilot:
            await pilot.pause()
            await app._submit_path(str(file_path))
            table = app.query_one(JobTable)
            assert table.row_count == 1
            assert table.get_row("job-1")[0] == "session.pdf"

    asyncio.run(run_test())


def test_all_jobs_tab_shows_global_db_rows():
    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/config/kie-templates":
            return httpx.Response(200, json=[])
        if request.url.path == "/jobs":
            return httpx.Response(
                200,
                json=[
                    {"job_id": "job-1", "status": "PENDING"},
                    {"job_id": "job-2", "status": "COMPLETED"},
                    {"job_id": "job-3", "status": "FAILED"},
                ],
            )
        return httpx.Response(404, json={"detail": "not found"})

    async def run_test():
        app = _build_app(handler)
        async with app.run_test() as pilot:
            await pilot.pause()
            table = app.query_one(JobTable)
            assert table.row_count == 0
            await _activate_jobs_tab(app, pilot, PipelineTUI.JOBS_TAB_ALL)
            assert table.row_count == 3

    asyncio.run(run_test())


def test_session_tab_filters_out_non_session_jobs_after_switch_back(tmp_path):
    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/config/kie-templates":
            return httpx.Response(200, json=[])
        if request.url.path == "/jobs" and request.method == "POST":
            return httpx.Response(200, json={"job_id": "job-session", "status": "PENDING"})
        if request.url.path == "/jobs":
            return httpx.Response(
                200,
                json=[
                    {"job_id": "job-other", "status": "COMPLETED", "file_name": "other.pdf"},
                    {"job_id": "job-session", "status": "PENDING", "file_name": "session.pdf"},
                ],
            )
        return httpx.Response(404, json={"detail": "not found"})

    file_path = tmp_path / "session.pdf"
    file_path.write_text("data", encoding="utf-8")

    async def run_test():
        app = _build_app(handler)
        async with app.run_test() as pilot:
            await pilot.pause()
            await app._submit_path(str(file_path))
            table = app.query_one(JobTable)
            assert table.row_count == 1
            assert table.get_row("job-session")[0] == "session.pdf"

            await _activate_jobs_tab(app, pilot, PipelineTUI.JOBS_TAB_ALL)
            assert table.row_count == 2

            await _activate_jobs_tab(app, pilot, PipelineTUI.JOBS_TAB_SESSION)
            assert table.row_count == 1
            assert table.get_row("job-session")[0] == "session.pdf"

    asyncio.run(run_test())


def test_ws_refresh_does_not_leak_other_users_into_session_tab():
    calls = {"jobs_get": 0}

    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/config/kie-templates":
            return httpx.Response(200, json=[])
        if request.url.path == "/jobs":
            calls["jobs_get"] += 1
            return httpx.Response(
                200,
                json=[{"job_id": "job-other", "status": "PROCESSING", "file_name": "other.pdf"}],
            )
        return httpx.Response(404, json={"detail": "not found"})

    async def run_test():
        app = _build_app(handler)
        async with app.run_test() as pilot:
            await pilot.pause()
            table = app.query_one(JobTable)
            assert table.row_count == 0
            initial_gets = calls["jobs_get"]
            await app._handle_ws_event(
                {"event": "job_status_changed", "job_id": "job-other", "status": "PROCESSING"}
            )
            assert calls["jobs_get"] == initial_gets + 1
            assert table.row_count == 0

    asyncio.run(run_test())


def test_job_table_does_not_poll_after_initial_load():
    calls = {"jobs_get": 0}

    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/config/kie-templates":
            return httpx.Response(200, json=[])
        if request.url.path == "/jobs":
            calls["jobs_get"] += 1
            return httpx.Response(200, json=[])
        return httpx.Response(404, json={"detail": "not found"})

    async def run_test():
        app = _build_app(handler)
        async with app.run_test() as pilot:
            await pilot.pause()
            initial_gets = calls["jobs_get"]
            await asyncio.sleep(2.2)
            assert calls["jobs_get"] == initial_gets

    asyncio.run(run_test())


def test_websocket_events_drive_table_refresh_without_queue_stats_refresh():
    calls = {"jobs_get": 0}

    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/config/kie-templates":
            return httpx.Response(200, json=[])
        if request.url.path == "/jobs":
            calls["jobs_get"] += 1
            return httpx.Response(200, json=[{"job_id": "job-1", "status": "PENDING"}])
        return httpx.Response(404, json={"detail": "not found"})

    async def run_test():
        app = _build_app(handler)
        async with app.run_test() as pilot:
            await pilot.pause()
            initial_gets = calls["jobs_get"]
            await app._handle_ws_event(
                {"event": "job_status_changed", "job_id": "job-1", "status": "PROCESSING"}
            )
            assert calls["jobs_get"] == initial_gets + 1
            await app._handle_ws_event({"event": "queue_stats_updated"})
            assert calls["jobs_get"] == initial_gets + 1

    asyncio.run(run_test())


def test_ws_selected_job_refreshes_on_processing_status():
    calls = {"jobs_get": 0, "job_get": 0}

    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/config/kie-templates":
            return httpx.Response(200, json=[])
        if request.url.path == "/jobs":
            calls["jobs_get"] += 1
            return httpx.Response(200, json=[{"job_id": "job-1", "status": "PROCESSING"}])
        if request.url.path == "/jobs/job-1":
            calls["job_get"] += 1
            return httpx.Response(200, json={"job_id": "job-1", "status": "PROCESSING"})
        return httpx.Response(404, json={"detail": "not found"})

    async def run_test():
        app = _build_app(handler)
        async with app.run_test() as pilot:
            await pilot.pause()
            app._active_job_id = "job-1"
            preview = app.query_one(KiePreview)
            preview.show_message("initial preview")
            initial_job_get = calls["job_get"]
            await app._handle_ws_event(
                {"event": "job_status_changed", "job_id": "job-1", "status": "PROCESSING"}
            )
            assert calls["job_get"] == initial_job_get + 1
            assert preview.last_error == "Job job-1 is PROCESSING"

    asyncio.run(run_test())


def test_ws_selected_job_completed_auto_fetches_results():
    calls = {"results_get": 0}

    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/config/kie-templates":
            return httpx.Response(200, json=[])
        if request.url.path == "/jobs":
            return httpx.Response(200, json=[{"job_id": "job-1", "status": "COMPLETED"}])
        if request.url.path == "/jobs/job-1":
            return httpx.Response(200, json={"job_id": "job-1", "status": "COMPLETED"})
        if request.url.path == "/jobs/job-1/results":
            calls["results_get"] += 1
            return httpx.Response(200, json={"key_info": {"field": "value"}})
        return httpx.Response(404, json={"detail": "not found"})

    async def run_test():
        app = _build_app(handler)
        async with app.run_test() as pilot:
            await pilot.pause()
            app._active_job_id = "job-1"
            await app._handle_ws_event(
                {"event": "job_status_changed", "job_id": "job-1", "status": "COMPLETED"}
            )
            preview = app.query_one(KiePreview)
            assert calls["results_get"] == 1
            assert preview.last_results is not None
            assert preview.last_results.get("key_info") == {"field": "value"}

    asyncio.run(run_test())


def test_ws_selected_job_completed_retries_results_then_succeeds():
    calls = {"results_get": 0}

    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/config/kie-templates":
            return httpx.Response(200, json=[])
        if request.url.path == "/jobs":
            return httpx.Response(200, json=[{"job_id": "job-1", "status": "COMPLETED"}])
        if request.url.path == "/jobs/job-1":
            return httpx.Response(200, json={"job_id": "job-1", "status": "COMPLETED"})
        if request.url.path == "/jobs/job-1/results":
            calls["results_get"] += 1
            if calls["results_get"] <= 3:
                return httpx.Response(503, json={"detail": "not ready"})
            return httpx.Response(200, json={"key_info": {"field": "value"}})
        return httpx.Response(404, json={"detail": "not found"})

    async def run_test():
        app = _build_app(handler)
        async with app.run_test() as pilot:
            await pilot.pause()
            app._active_job_id = "job-1"
            await app._handle_ws_event(
                {"event": "job_status_changed", "job_id": "job-1", "status": "COMPLETED"}
            )
            preview = app.query_one(KiePreview)
            assert calls["results_get"] == 4
            assert preview.last_results is not None
            assert preview.last_results.get("key_info") == {"field": "value"}

    asyncio.run(run_test())


def test_ws_selected_job_completed_retries_exhausted_sets_error():
    calls = {"results_get": 0}

    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/config/kie-templates":
            return httpx.Response(200, json=[])
        if request.url.path == "/jobs":
            return httpx.Response(200, json=[{"job_id": "job-1", "status": "COMPLETED"}])
        if request.url.path == "/jobs/job-1":
            return httpx.Response(200, json={"job_id": "job-1", "status": "COMPLETED"})
        if request.url.path == "/jobs/job-1/results":
            calls["results_get"] += 1
            return httpx.Response(503, json={"detail": "not ready"})
        return httpx.Response(404, json={"detail": "not found"})

    async def run_test():
        app = _build_app(handler)
        async with app.run_test() as pilot:
            await pilot.pause()
            app._active_job_id = "job-1"
            preview = app.query_one(KiePreview)
            preview.show_message("initial preview")
            await app._handle_ws_event(
                {"event": "job_status_changed", "job_id": "job-1", "status": "COMPLETED"}
            )
            assert calls["results_get"] == 4
            assert "Failed to load results for job-1" in app.status_message
            assert preview.last_error == "initial preview"
            assert preview.last_results is None

    asyncio.run(run_test())


def test_job_table_status_colors_are_applied():
    jobs = [
        {"job_id": "job-completed", "status": "COMPLETED"},
        {"job_id": "job-partial", "status": "COMPLETED_PARTIAL"},
        {"job_id": "job-pending", "status": "PENDING"},
        {"job_id": "job-processing", "status": "PROCESSING"},
        {"job_id": "job-kie", "status": "KIE_RUNNING"},
        {"job_id": "job-failed", "status": "FAILED"},
        {"job_id": "job-timeout", "status": "TIMED_OUT"},
        {"job_id": "job-interrupted", "status": "INTERRUPTED"},
    ]

    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/config/kie-templates":
            return httpx.Response(200, json=[])
        if request.url.path == "/jobs":
            return httpx.Response(200, json=jobs)
        return httpx.Response(404, json={"detail": "not found"})

    expected_styles = {
        "job-completed": "green",
        "job-partial": "orange3",
        "job-pending": "yellow",
        "job-processing": "cyan",
        "job-kie": "bright_cyan",
        "job-failed": "red",
        "job-timeout": "red",
        "job-interrupted": "red",
    }

    async def run_test():
        app = _build_app(handler)
        async with app.run_test() as pilot:
            await pilot.pause()
            await _activate_jobs_tab(app, pilot, PipelineTUI.JOBS_TAB_ALL)
            table = app.query_one(JobTable)
            for job_id, expected_style in expected_styles.items():
                status_cell = table.get_row(job_id)[1]
                assert isinstance(status_cell, Text)
                assert status_cell.style == expected_style

    asyncio.run(run_test())


def test_job_table_prefers_original_filename_from_metadata():
    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/config/kie-templates":
            return httpx.Response(200, json=[])
        if request.url.path == "/jobs":
            return httpx.Response(
                200,
                json=[
                    {
                        "job_id": "job-1",
                        "status": "PENDING",
                        "input_path": "input/uploads/8ee4478d-2a07-4304-b7b0-ce2f1160df3a.pdf",
                        "metadata": {"original_file_name": "invoice_0042.png"},
                    }
                ],
            )
        return httpx.Response(404, json={"detail": "not found"})

    async def run_test():
        app = _build_app(handler)
        async with app.run_test() as pilot:
            await pilot.pause()
            await _activate_jobs_tab(app, pilot, PipelineTUI.JOBS_TAB_ALL)
            table = app.query_one(JobTable)
            file_cell = table.get_row("job-1")[0]
            assert file_cell == "invoice_0042.png"

    asyncio.run(run_test())


def test_kie_preview_fetches_results():
    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/config/kie-templates":
            return httpx.Response(200, json=[])
        if request.url.path == "/jobs/job-1":
            return httpx.Response(200, json={"job_id": "job-1", "status": "COMPLETED"})
        if request.url.path == "/jobs/job-1/results":
            return httpx.Response(200, json={"key_info": {"field": "value"}})
        if request.url.path == "/jobs":
            return httpx.Response(200, json=[])
        return httpx.Response(404, json={"detail": "not found"})

    async def run_test():
        app = _build_app(handler)
        async with app.run_test() as pilot:
            await pilot.pause()
            await app.handle_job_selected("job-1")
            preview = app.query_one(KiePreview)
            assert preview.last_results is not None
            assert preview.last_results.get("key_info") == {"field": "value"}

    asyncio.run(run_test())


# ═══════════════════════════════════════════════════════════════════
# KIE Preset Screen tests
# ═══════════════════════════════════════════════════════════════════

def _std_handler(request):
    """Minimal handler for health + empty templates + empty jobs."""
    if request.url.path == "/health":
        return httpx.Response(200, json={"status": "healthy"})
    if request.url.path == "/config/kie-templates":
        if request.method == "POST":
            return httpx.Response(200, json={"status": "saved", "name": "test"})
        return httpx.Response(200, json=[{"name": "invoice"}])
    if request.url.path == "/jobs":
        return httpx.Response(200, json=[])
    return httpx.Response(404, json={"detail": "not found"})


def test_add_preset_button_exists():
    async def run_test():
        app = _build_app(_std_handler)
        async with app.run_test() as pilot:
            await pilot.pause()
            btn = app.query_one("#add-preset-btn", Button)
            assert btn is not None

    asyncio.run(run_test())


def test_add_preset_button_opens_screen():
    async def run_test():
        app = _build_app(_std_handler)
        async with app.run_test() as pilot:
            await pilot.pause()
            btn = app.query_one("#add-preset-btn", Button)
            await pilot.click(btn)
            await pilot.pause()
            # The KiePresetScreen should now be the active screen
            assert isinstance(app.screen, KiePresetScreen)

    asyncio.run(run_test())


def test_preset_screen_prompt_builder_mode_default():
    async def run_test():
        app = _build_app(_std_handler)
        async with app.run_test() as pilot:
            await pilot.pause()
            await pilot.click(app.query_one("#add-preset-btn", Button))
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, KiePresetScreen)
            # Builder section visible, force section hidden
            assert screen.query_one("#builder-section").display is True
            assert screen.query_one("#force-section").display is False

    asyncio.run(run_test())


def test_preset_screen_force_prompt_mode():
    async def run_test():
        app = _build_app(_std_handler)
        async with app.run_test() as pilot:
            await pilot.pause()
            await pilot.click(app.query_one("#add-preset-btn", Button))
            await pilot.pause()
            screen = app.screen
            # Click the "Force User Prompt" radio button
            force_radio = screen.query_one("#mode-force")
            await pilot.click(force_radio)
            await pilot.pause()
            # Force section visible, builder hidden
            assert screen.query_one("#builder-section").display is False
            assert screen.query_one("#force-section").display is True

    asyncio.run(run_test())


def test_preset_screen_name_required():
    async def run_test():
        app = _build_app(_std_handler)
        async with app.run_test() as pilot:
            await pilot.pause()
            await pilot.click(app.query_one("#add-preset-btn", Button))
            await pilot.pause()
            screen = app.screen
            # Leave name empty, click save
            await pilot.click(screen.query_one("#save-btn", Button))
            await pilot.pause()
            # Error should be displayed
            error_label = screen.query_one("#error-label")
            assert "required" in str(error_label.renderable).lower()
            # Should still be on the preset screen
            assert isinstance(app.screen, KiePresetScreen)

    asyncio.run(run_test())


def test_preset_screen_cancel_returns():
    async def run_test():
        app = _build_app(_std_handler)
        async with app.run_test() as pilot:
            await pilot.pause()
            await pilot.click(app.query_one("#add-preset-btn", Button))
            await pilot.pause()
            assert isinstance(app.screen, KiePresetScreen)
            await pilot.click(app.screen.query_one("#cancel-btn", Button))
            await pilot.pause()
            # Should be back on the main screen
            assert not isinstance(app.screen, KiePresetScreen)

    asyncio.run(run_test())


def test_preset_screen_save_to_db():
    calls = {"posts": 0}

    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/config/kie-templates":
            if request.method == "POST":
                calls["posts"] += 1
                return httpx.Response(200, json={"status": "saved", "name": "test"})
            return httpx.Response(200, json=[{"name": "invoice"}])
        if request.url.path == "/jobs":
            return httpx.Response(200, json=[])
        return httpx.Response(404, json={"detail": "not found"})

    async def run_test():
        app = _build_app(handler)
        async with app.run_test() as pilot:
            await pilot.pause()
            await pilot.click(app.query_one("#add-preset-btn", Button))
            await pilot.pause()
            screen = app.screen
            # Fill in the name
            name_input = screen.query_one("#preset-name", Input)
            name_input.value = "my_test_preset"
            # Fill extraction keys
            keys_input = screen.query_one("#extraction-keys-input", Input)
            keys_input.value = "name, date, amount"
            # Save (default is DB + builder mode)
            await pilot.click(screen.query_one("#save-btn", Button))
            await pilot.pause()
            await pilot.pause()  # allow worker to run
            assert calls["posts"] == 1

    asyncio.run(run_test())


def test_preset_screen_save_to_local(tmp_path, monkeypatch):
    local_file = tmp_path / "presets.json"
    import pipeline.tui.widgets.kie_preset_screen as mod
    monkeypatch.setattr(mod, "LOCAL_PRESETS_PATH", local_file)

    async def run_test():
        app = _build_app(_std_handler)
        async with app.run_test() as pilot:
            await pilot.pause()
            await pilot.click(app.query_one("#add-preset-btn", Button))
            await pilot.pause()
            screen = app.screen
            # Fill name
            name_input = screen.query_one("#preset-name", Input)
            name_input.value = "local_preset"
            # Switch to local save destination
            dest_local = screen.query_one("#dest-local")
            await pilot.click(dest_local)
            await pilot.pause()
            # Save
            await pilot.click(screen.query_one("#save-btn", Button))
            await pilot.pause()
            await pilot.pause()
            # The file should exist with our preset
            assert local_file.exists()
            data = json.loads(local_file.read_text(encoding="utf-8"))
            assert len(data) == 1
            assert data[0]["name"] == "local_preset"

    asyncio.run(run_test())


def test_local_presets_appear_in_selector(tmp_path, monkeypatch):
    local_file = tmp_path / "presets.json"
    local_file.write_text(
        json.dumps([{"name": "local_one", "description": "test"}]),
        encoding="utf-8",
    )
    import pipeline.tui.widgets.kie_preset_screen as mod
    monkeypatch.setattr(mod, "LOCAL_PRESETS_PATH", local_file)

    async def run_test():
        app = _build_app(_std_handler)
        async with app.run_test() as pilot:
            await pilot.pause()
            selector = app.query_one(KieSelector)
            # Should have invoice (db) + 📂 local_one + Custom
            option_values = [opt[1] for opt in selector._options]
            assert "invoice" in option_values
            assert "__local__:local_one" in option_values
            assert "__custom__" in option_values

    asyncio.run(run_test())


def test_submit_with_local_preset(tmp_path, monkeypatch):
    local_file = tmp_path / "local_presets.json"
    local_file.write_text(
        json.dumps([{
            "name": "my_local",
            "system_prompt": "You are a test.",
            "extraction_keys": ["field_a"],
            "validation_rules": {},
            "regex_patterns": {},
            "regex_descriptions": {},
            "force_prompt": {},
        }]),
        encoding="utf-8",
    )
    import pipeline.tui.widgets.kie_preset_screen as mod
    monkeypatch.setattr(mod, "LOCAL_PRESETS_PATH", local_file)

    calls = {"posts": 0, "has_config": False, "has_template": False}

    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/config/kie-templates":
            return httpx.Response(200, json=[])
        if request.url.path == "/jobs" and request.method == "POST":
            calls["posts"] += 1
            content = request.content or b""
            if b"kie_config" in content:
                calls["has_config"] = True
            if b"kie_template" in content:
                calls["has_template"] = True
            return httpx.Response(200, json={"job_id": "job-1", "status": "PENDING"})
        if request.url.path == "/jobs":
            return httpx.Response(200, json=[])
        return httpx.Response(404, json={"detail": "not found"})

    doc = tmp_path / "doc.pdf"
    doc.write_text("data", encoding="utf-8")

    async def run_test():
        app = _build_app(handler)
        async with app.run_test() as pilot:
            await pilot.pause()
            selector = app.query_one(KieSelector)
            selector.value = "__local__:my_local"
            await app._submit_path(str(doc))
            assert calls["posts"] == 1
            # Should send kie_config (inline), NOT kie_template
            assert calls["has_config"] is True
            assert calls["has_template"] is False

    asyncio.run(run_test())

