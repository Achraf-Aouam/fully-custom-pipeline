"""
Tests for Phase 5 WebSocket integration.

Tests cover the ConnectionManager, the /ws endpoint, broadcasts on job
creation, broadcasts on status changes, multi-client scenarios, and
client disconnect resilience.
"""

import asyncio
import json
import threading
import time
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from starlette.testclient import TestClient

from pipeline.api.main import app
from pipeline.api.ws_manager import ConnectionManager

from configs.key_info_config import KeyInfoConfig
from pipeline.core.job_store import JobStore, JobStatus
from pipeline.core.queue import ResultQueue, StatusQueue, JobResult, JobEvent
from pipeline.core.result_receiver import ResultReceiver
from pipeline.core.status_receiver import StatusReceiver


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("PIPELINE_PRESET", "fast")
    monkeypatch.setenv("PIPELINE_NUM_WORKERS", "1")
    monkeypatch.setenv("PIPELINE_DB_PATH", str(tmp_path / "ws_jobs.db"))
    monkeypatch.setenv("PIPELINE_QUEUE_MAXSIZE", "10")
    with TestClient(app) as client:
        yield client


# ---------------------------------------------------------------------------
# ConnectionManager unit tests
# ---------------------------------------------------------------------------


class TestConnectionManager:
    def test_connect_and_disconnect(self):
        mgr = ConnectionManager()
        ws = AsyncMock()
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(mgr.connect(ws))
            assert mgr.active_connections == 1

            mgr.disconnect(ws)
            assert mgr.active_connections == 0
        finally:
            loop.close()

    def test_disconnect_unknown_ws(self):
        mgr = ConnectionManager()
        ws = AsyncMock()
        mgr.disconnect(ws)  # should not raise
        assert mgr.active_connections == 0

    def test_broadcast_sends_to_all(self):
        mgr = ConnectionManager()
        ws1 = AsyncMock()
        ws2 = AsyncMock()

        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(mgr.connect(ws1))
            loop.run_until_complete(mgr.connect(ws2))
            assert mgr.active_connections == 2

            msg = {"event": "job_created", "job_id": "test-1"}
            loop.run_until_complete(mgr.broadcast(msg))

            expected = json.dumps(msg)
            ws1.send_text.assert_called_once_with(expected)
            ws2.send_text.assert_called_once_with(expected)
        finally:
            loop.close()

    def test_broadcast_removes_broken_connections(self):
        mgr = ConnectionManager()
        ws_ok = AsyncMock()
        ws_broken = AsyncMock()
        ws_broken.send_text.side_effect = RuntimeError("connection closed")

        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(mgr.connect(ws_ok))
            loop.run_until_complete(mgr.connect(ws_broken))
            assert mgr.active_connections == 2

            loop.run_until_complete(mgr.broadcast({"event": "test"}))
            assert mgr.active_connections == 1  # broken removed
        finally:
            loop.close()

    def test_broadcast_no_connections(self):
        mgr = ConnectionManager()
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(mgr.broadcast({"event": "noop"}))  # should not raise
        finally:
            loop.close()


# ---------------------------------------------------------------------------
# WebSocket endpoint integration tests
# ---------------------------------------------------------------------------


class TestWebSocketEndpoint:
    def test_ws_connect_disconnect(self, client):
        """Test basic WebSocket connection and disconnection lifecycle."""
        with client.websocket_connect("/ws") as ws:
            ws.send_text("ping")

    def test_ws_receives_job_created_on_submit(self, client, tmp_path):
        """Submit a job from a background thread while WS listens on main thread."""
        file_path = tmp_path / "ws_test.txt"
        file_path.write_text("dummy", encoding="utf-8")

        received = []
        submit_result = {}

        def submit_in_background():
            """Submit job via a fresh TestClient session (HTTP only)."""
            time.sleep(0.3)  # wait for WS to be connected
            with open(file_path, "rb") as f:
                resp = client.post(
                    "/jobs",
                    files={"file": (file_path.name, f, "application/octet-stream")},
                )
            submit_result["status_code"] = resp.status_code
            submit_result["job_id"] = resp.json().get("job_id")

        t = threading.Thread(target=submit_in_background)
        t.start()

        with client.websocket_connect("/ws") as ws:
            # Read messages until timeout or we get what we need
            deadline = time.time() + 8.0
            while time.time() < deadline:
                try:
                    raw = ws.receive_text()
                    received.append(json.loads(raw))
                except Exception:
                    break
                # Stop after we have a few messages
                if len(received) >= 4:
                    break

        t.join(timeout=10)

        assert submit_result.get("status_code") == 200

        events = [m.get("event") for m in received]
        # We should see at least job_created and queue_stats_updated from submission,
        # and possibly job_status_changed from the worker
        assert "job_created" in events or "job_status_changed" in events

    def test_multiple_clients_both_connect(self, client):
        """Two WebSocket clients can connect simultaneously."""
        with client.websocket_connect("/ws") as ws1:
            ws1.send_text("hello from ws1")
            with client.websocket_connect("/ws") as ws2:
                ws2.send_text("hello from ws2")

    def test_client_disconnect_doesnt_crash(self, client, tmp_path):
        """Disconnecting one client should not affect the server."""
        file_path = tmp_path / "ws_disco.txt"
        file_path.write_text("dummy", encoding="utf-8")

        # Connect and immediately disconnect a client
        with client.websocket_connect("/ws") as ws1:
            ws1.send_text("hello")
        # ws1 is now disconnected

        # Server should still work normally
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_ws_receives_status_change_events(self, client, tmp_path):
        """Submit a job and watch for status events on the WS."""
        file_path = tmp_path / "ws_status.txt"
        file_path.write_text("dummy", encoding="utf-8")

        received = []

        def submit_in_background():
            time.sleep(0.3)
            with open(file_path, "rb") as f:
                client.post(
                    "/jobs",
                    files={"file": (file_path.name, f, "application/octet-stream")},
                )

        t = threading.Thread(target=submit_in_background)
        t.start()

        with client.websocket_connect("/ws") as ws:
            deadline = time.time() + 8.0
            while time.time() < deadline:
                try:
                    raw = ws.receive_text()
                    received.append(json.loads(raw))
                except Exception:
                    break
                if len(received) >= 6:
                    break

        t.join(timeout=10)

        events = [m.get("event") for m in received]
        # At minimum we expect events from the submission
        assert len(events) > 0
        # At least one must be a valid event type
        valid_events = {"job_created", "job_status_changed", "queue_stats_updated"}
        assert any(e in valid_events for e in events)


# ---------------------------------------------------------------------------
# on_broadcast callback unit tests (ResultReceiver & StatusReceiver)
# ---------------------------------------------------------------------------


@pytest.fixture
def broadcast_store(tmp_path):
    return JobStore(db_path=str(tmp_path / "broadcast_test.db"))


class TestResultReceiverBroadcast:
    def test_on_broadcast_emits_correct_events(self, broadcast_store):
        """on_broadcast should be called with job_status_changed and queue_stats_updated."""
        broadcasts = []

        job_id = broadcast_store.create_job("/in/a.pdf", "/out/a")
        receiver = ResultReceiver(
            result_queue=ResultQueue(),
            job_store=broadcast_store,
            global_kie_config=KeyInfoConfig(),
            on_broadcast=lambda msg: broadcasts.append(msg),
        )

        receiver._handle_result(
            JobResult(
                job_id=job_id,
                status="failed",
                output_dir="/out/a",
                markdown_path=None,
                kie_config=None,
                error="boom",
            )
        )

        events = [b["event"] for b in broadcasts]
        assert "job_status_changed" in events
        assert "queue_stats_updated" in events

        status_msg = [b for b in broadcasts if b["event"] == "job_status_changed"][0]
        assert status_msg["job_id"] == job_id
        assert status_msg["status"] == "FAILED"

    def test_on_broadcast_error_doesnt_crash(self, broadcast_store):
        """A broken on_broadcast callback must not kill the receiver."""
        def broken_callback(msg):
            raise RuntimeError("callback exploded")

        job_id = broadcast_store.create_job("/in/b.pdf", "/out/b")
        receiver = ResultReceiver(
            result_queue=ResultQueue(),
            job_store=broadcast_store,
            global_kie_config=KeyInfoConfig(),
            on_broadcast=broken_callback,
        )

        # Should not raise
        receiver._handle_result(
            JobResult(
                job_id=job_id,
                status="failed",
                output_dir="/out/b",
                markdown_path=None,
                kie_config=None,
                error="fail",
            )
        )

        # Job status should still be updated despite callback failure
        job = broadcast_store.get_job(job_id)
        assert job.status == JobStatus.FAILED


class TestStatusReceiverBroadcast:
    def test_on_broadcast_emits_processing_event(self, broadcast_store):
        """on_broadcast should fire when a job transitions to PROCESSING."""
        broadcasts = []

        job_id = broadcast_store.create_job("/in/c.pdf", "/out/c")
        # Job starts as PENDING
        receiver = StatusReceiver(
            status_queue=StatusQueue(),
            job_store=broadcast_store,
            on_broadcast=lambda msg: broadcasts.append(msg),
        )

        receiver._handle_event(JobEvent(job_id=job_id, event="started"))

        events = [b["event"] for b in broadcasts]
        assert "job_status_changed" in events
        assert "queue_stats_updated" in events

        status_msg = [b for b in broadcasts if b["event"] == "job_status_changed"][0]
        assert status_msg["job_id"] == job_id
        assert status_msg["status"] == "PROCESSING"

    def test_on_broadcast_error_doesnt_crash(self, broadcast_store):
        """A broken on_broadcast callback must not kill the status receiver."""
        def broken_callback(msg):
            raise RuntimeError("callback exploded")

        job_id = broadcast_store.create_job("/in/d.pdf", "/out/d")
        receiver = StatusReceiver(
            status_queue=StatusQueue(),
            job_store=broadcast_store,
            on_broadcast=broken_callback,
        )

        # Should not raise
        receiver._handle_event(JobEvent(job_id=job_id, event="started"))

        # Job should still transition to PROCESSING
        job = broadcast_store.get_job(job_id)
        assert job.status == JobStatus.PROCESSING

