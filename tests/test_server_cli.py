import httpx
from click.testing import CliRunner

import pipeline.cli_client as cli_client
import pipeline.server as server


def test_server_status_healthy(monkeypatch):
    def fake_get(url, timeout=3.0):
        return httpx.Response(200)

    monkeypatch.setattr(server.httpx, "get", fake_get)

    runner = CliRunner()
    result = runner.invoke(cli_client.cli, ["server", "status"])

    assert result.exit_code == 0
    assert "Server healthy" in result.output


def test_server_start_daemon_writes_pid(monkeypatch, tmp_path):
    pid_file = tmp_path / "server.pid"
    monkeypatch.setattr(server, "PID_FILE", pid_file)
    monkeypatch.setattr(server, "_health_check", lambda *_: False)

    class DummyProcess:
        def __init__(self, pid):
            self.pid = pid

    def fake_popen(*args, **kwargs):
        return DummyProcess(12345)

    monkeypatch.setattr(server.subprocess, "Popen", fake_popen)

    runner = CliRunner()
    result = runner.invoke(
        cli_client.cli,
        ["server", "start", "--daemon", "--host", "127.0.0.1", "--port", "8001"],
    )

    assert result.exit_code == 0
    assert pid_file.exists()
    assert pid_file.read_text(encoding="utf-8").strip() == "12345"


def test_server_stop_uses_pid(monkeypatch, tmp_path):
    pid_file = tmp_path / "server.pid"
    pid_file.write_text("222", encoding="utf-8")

    monkeypatch.setattr(server, "PID_FILE", pid_file)
    monkeypatch.setattr(server, "_health_check", lambda *_: False)
    monkeypatch.setattr(server, "_pid_is_running", lambda *_: True)

    calls = []

    def fake_kill(pid, sig):
        calls.append((pid, sig))

    monkeypatch.setattr(server.os, "kill", fake_kill)

    runner = CliRunner()
    result = runner.invoke(cli_client.cli, ["server", "stop"])

    assert result.exit_code == 0
    assert calls and calls[0][0] == 222
    assert not pid_file.exists()
