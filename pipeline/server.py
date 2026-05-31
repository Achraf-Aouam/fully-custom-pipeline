"""Server management commands for the pipeline API."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Optional

import click
import httpx


DEFAULT_API_URL = "http://localhost:8000"
PID_FILE = Path("output/server.pid")


def _health_check(api_url: str) -> bool:
    try:
        resp = httpx.get(f"{api_url}/health", timeout=3.0)
    except httpx.RequestError:
        return False
    return resp.status_code == 200


def _pid_is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


@click.group()
def server() -> None:
    """Manage the pipeline API server."""


@server.command()
@click.option("--host", default="0.0.0.0")
@click.option("--port", default=8000, type=int)
@click.option("--workers", default=1, type=int)
@click.option("--preset", default=None)
@click.option("--daemon/--no-daemon", default=False)
def start(
    host: str, port: int, workers: int, preset: Optional[str], daemon: bool
) -> None:
    check_host = "127.0.0.1" if host == "0.0.0.0" else host
    api_url = f"http://{check_host}:{port}"
    if _health_check(api_url):
        click.echo("Server already running")
        return

    if PID_FILE.exists():
        try:
            pid = int(PID_FILE.read_text(encoding="utf-8"))
        except ValueError:
            pid = None

        if pid and _pid_is_running(pid):
            click.echo(f"Server already running (PID {pid})")
            return

        PID_FILE.unlink(missing_ok=True)

    env = os.environ.copy()
    if preset:
        env["PIPELINE_PRESET"] = preset
    env["PIPELINE_NUM_WORKERS"] = str(workers)

    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "pipeline.api.main:app",
        "--host",
        host,
        "--port",
        str(port),
        "--workers",
        str(workers),
    ]

    if daemon:
        PID_FILE.parent.mkdir(parents=True, exist_ok=True)
        creation_flags = 0
        if os.name == "nt":
            creation_flags = subprocess.CREATE_NEW_PROCESS_GROUP
        process = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creation_flags,
        )
        PID_FILE.write_text(str(process.pid), encoding="utf-8")
        click.echo(f"Server started (PID {process.pid})")
    else:
        subprocess.run(cmd, env=env, check=False)


@server.command()
def stop() -> None:
    if _health_check(DEFAULT_API_URL):
        click.echo("Server reachable. Stopping using PID file.")
    if not PID_FILE.exists():
        click.echo("No PID file found. Is the server running?")
        return

    try:
        pid = int(PID_FILE.read_text(encoding="utf-8"))
    except ValueError:
        click.echo("PID file is invalid. Remove output/server.pid manually.")
        return

    if not _pid_is_running(pid):
        PID_FILE.unlink(missing_ok=True)
        click.echo("Server not running. Cleaned stale PID file.")
        return

    os.kill(pid, signal.SIGTERM)
    PID_FILE.unlink(missing_ok=True)
    click.echo("Server stopped")


@server.command()
@click.option("--api-url", default=DEFAULT_API_URL, envvar="PIPELINE_API_URL")
def status(api_url: str) -> None:
    if _health_check(api_url):
        click.echo("Server healthy")
        return
    click.echo("Server unreachable")
