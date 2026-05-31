"""
CLI client for the document processing pipeline.
All commands communicate with the FastAPI server via HTTP.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import click
import httpx

from pipeline.server import server


DEFAULT_API_URL = "http://localhost:8000"
SUPPORTED_EXTS = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}
TERMINAL_STATUSES = {
    "COMPLETED",
    "COMPLETED_PARTIAL",
    "FAILED",
    "TIMED_OUT",
    "INTERRUPTED",
}


class CLIContext:
    def __init__(self, api_url: str):
        self.api_url = api_url
        self.client = httpx.Client(base_url=api_url, timeout=30.0)

    def close(self) -> None:
        self.client.close()


@click.group()
@click.option("--api-url", default=DEFAULT_API_URL, envvar="PIPELINE_API_URL")
@click.pass_context
def cli(ctx: click.Context, api_url: str) -> None:
    """Document Processing Pipeline CLI."""
    ctx.obj = CLIContext(api_url)


@cli.result_callback()
@click.pass_context
def cleanup(ctx: click.Context, *args: Any, **kwargs: Any) -> None:
    if ctx.obj:
        ctx.obj.close()


def _fail(message: str) -> None:
    raise click.ClickException(message)


def _safe_json(resp: httpx.Response) -> Dict[str, Any]:
    try:
        payload = resp.json()
    except Exception:
        return {}
    if isinstance(payload, dict):
        return payload
    return {}


def _format_error(resp: httpx.Response) -> str:
    payload = _safe_json(resp)
    detail = payload.get("detail") if payload else None
    if detail:
        return f"{resp.status_code} {detail}"
    return f"{resp.status_code} {resp.text}"


def _request(
    client: httpx.Client, method: str, path: str, **kwargs: Any
) -> httpx.Response:
    try:
        resp = client.request(method, path, **kwargs)
    except httpx.RequestError as exc:
        _fail(f"API unreachable: {exc}")
    if resp.status_code != 200:
        _fail(_format_error(resp))
    return resp


def _ensure_api_ready(client: httpx.Client) -> None:
    try:
        resp = client.get("/health")
    except httpx.RequestError as exc:
        _fail(f"API unreachable: {exc}")
    if resp.status_code != 200:
        _fail(_format_error(resp))


def _load_json_file(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    config_path = Path(path)
    if not config_path.exists() or not config_path.is_file():
        _fail(f"KIE config not found: {config_path}")
    raw = config_path.read_text(encoding="utf-8")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        _fail(f"KIE config is not valid JSON: {exc}")
    return json.dumps(parsed)


def _poll_until_done(client: httpx.Client, job_id: str, interval: float = 2.0) -> None:
    while True:
        resp = _request(client, "GET", f"/jobs/{job_id}")
        job = resp.json()
        status = job.get("status")
        click.echo(f"{job_id} -> {status}")
        if status in TERMINAL_STATUSES:
            _print_job(job)
            return
        time.sleep(interval)


def _print_job(job: Dict[str, Any]) -> None:
    click.echo(json.dumps(job, indent=2))


def _print_job_summary(job: Dict[str, Any]) -> None:
    job_id = job.get("job_id")
    status = job.get("status")
    created_at = job.get("created_at")
    queue_position = job.get("queue_position")
    eta = job.get("estimated_wait_seconds")
    extra = ""
    if queue_position:
        extra = f" | queue={queue_position}"
        if eta is not None:
            extra = f"{extra} eta={eta:.1f}s"
    click.echo(f"{job_id} | {status} | {created_at}{extra}")


def _collect_supported_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix.lower() in SUPPORTED_EXTS else []
    if path.is_dir():
        return sorted(
            [p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS]
        )
    return []


def _result_output_dir(session_dir: Path, requested_path: Path, file_path: Path) -> Path:
    if requested_path.is_file():
        candidate = session_dir / file_path.name
        if not candidate.exists():
            return candidate
        suffix = 2
        while True:
            candidate = session_dir / f"{file_path.name}__{suffix}"
            if not candidate.exists():
                return candidate
            suffix += 1
    return session_dir / requested_path.name / file_path.relative_to(requested_path)


def _save_result_payload(output_dir: Path, results: Dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "document.md").write_text(results.get("markdown") or "", encoding="utf-8")
    result_payload = results.get("key_info")
    if result_payload is None:
        result_payload = results
    (output_dir / "result.json").write_text(
        json.dumps(result_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _list_kie_template_names(client: httpx.Client) -> list[str]:
    resp = _request(client, "GET", "/config/kie-templates")
    payload = resp.json()
    names: list[str] = []
    for item in payload:
        if isinstance(item, dict) and item.get("name"):
            names.append(str(item["name"]))
    return sorted(set(names))


@cli.command()
@click.argument("input_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--kie-template", default=None, help="KIE template name")
@click.option("--kie-config", default=None, help="Path to KIE config JSON file")
@click.option("--webhook-url", default=None, help="Webhook URL")
@click.option("--wait/--no-wait", default=True, help="Wait for completion")
@click.option(
    "--use-input-path/--upload",
    default=False,
    help="Send input_path instead of uploading the file",
)
@click.pass_context
def submit(
    ctx: click.Context,
    input_path: str,
    kie_template: Optional[str],
    kie_config: Optional[str],
    webhook_url: Optional[str],
    wait: bool,
    use_input_path: bool,
) -> None:
    """Submit a single document for processing."""
    client = ctx.obj.client
    _ensure_api_ready(client)

    if kie_template and kie_config:
        _fail("Provide either --kie-template or --kie-config, not both")

    file_path = Path(input_path)
    data: Dict[str, Any] = {}
    if kie_template:
        data["kie_template"] = kie_template
    if kie_config:
        data["kie_config"] = _load_json_file(kie_config)
    if webhook_url:
        data["webhook_url"] = webhook_url

    if use_input_path:
        data["input_path"] = str(file_path.resolve())
        resp = _request(client, "POST", "/jobs", data=data)
    else:
        with file_path.open("rb") as handle:
            files = {"file": (file_path.name, handle, "application/octet-stream")}
            resp = _request(client, "POST", "/jobs", data=data, files=files)

    payload = resp.json()
    click.echo(f"Submitted job: {payload['job_id']}")
    if payload.get("queue_position"):
        click.echo(f"Queue position: {payload['queue_position']}")
    if payload.get("estimated_wait_seconds") is not None:
        click.echo(f"Estimated wait: {payload['estimated_wait_seconds']:.1f}s")

    if wait:
        _poll_until_done(client, payload["job_id"], interval=2.0)


@cli.command()
@click.argument("job_id")
@click.pass_context
def status(ctx: click.Context, job_id: str) -> None:
    """Get the status of a single job."""
    client = ctx.obj.client
    _ensure_api_ready(client)
    resp = _request(client, "GET", f"/jobs/{job_id}")
    _print_job(resp.json())


@cli.command()
@click.option("--status", "status_filter", default=None)
@click.option("--limit", default=20, show_default=True)
@click.pass_context
def jobs(ctx: click.Context, status_filter: Optional[str], limit: int) -> None:
    """List recent jobs."""
    client = ctx.obj.client
    _ensure_api_ready(client)
    params = {"limit": limit}
    if status_filter:
        params["status"] = status_filter
    resp = _request(client, "GET", "/jobs", params=params)
    jobs_payload = resp.json()
    for job in jobs_payload:
        _print_job_summary(job)


@cli.command()
@click.pass_context
def queue(ctx: click.Context) -> None:
    """Show queue statistics."""
    client = ctx.obj.client
    _ensure_api_ready(client)
    resp = _request(client, "GET", "/queue/stats")

    stats = resp.json()
    click.echo(f"Pending:          {stats.get('pending_count', 0)}")
    click.echo(f"Processing:       {stats.get('processing_count', 0)}")
    click.echo(f"KIE running:      {stats.get('kie_running_count', 0)}")
    click.echo(f"Completed:        {stats.get('completed_count', 0)}")
    click.echo(f"Completed partial:{stats.get('completed_partial_count', 0)}")
    click.echo(f"Failed:           {stats.get('failed_count', 0)}")
    click.echo(f"Interrupted:      {stats.get('interrupted_count', 0)}")
    click.echo(f"Timed out:        {stats.get('timed_out_count', 0)}")
    click.echo(f"Avg time:         {stats.get('avg_processing_time', 'N/A')}s")
    click.echo(f"Queue capacity:   {stats.get('queue_capacity', 'N/A')}")
    click.echo(f"Queue utilization:{stats.get('queue_utilization', 'N/A')}")


@cli.command()
@click.pass_context
def templates(ctx: click.Context) -> None:
    """List KIE templates available on the server."""
    client = ctx.obj.client
    _ensure_api_ready(client)
    resp = _request(client, "GET", "/config/kie-templates")
    templates_payload = resp.json()
    if not templates_payload:
        click.echo("No templates found")
        return
    for tmpl in templates_payload:
        name = tmpl.get("name")
        desc = tmpl.get("description", "")
        click.echo(f"- {name}: {desc}")


@cli.command()
@click.argument("input_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--kie-template", default=None)
@click.option("--recursive/--no-recursive", default=True)
@click.option(
    "--use-input-path/--upload",
    default=False,
    help="Send input_path instead of uploading files",
)
@click.pass_context
def batch(
    ctx: click.Context,
    input_dir: str,
    kie_template: Optional[str],
    recursive: bool,
    use_input_path: bool,
) -> None:
    """Submit all files under a directory."""
    client = ctx.obj.client
    _ensure_api_ready(client)
    base_path = Path(input_dir)
    pattern = "**/*" if recursive else "*"
    files = [path for path in base_path.glob(pattern) if path.is_file()]

    if not files:
        click.echo("No files found")
        return

    submitted: list[str] = []
    for file_path in files:
        data: Dict[str, Any] = {}
        if kie_template:
            data["kie_template"] = kie_template

        try:
            if use_input_path:
                data["input_path"] = str(file_path.resolve())
                resp = client.post("/jobs", data=data)
            else:
                with file_path.open("rb") as handle:
                    resp = client.post(
                        "/jobs",
                        data=data,
                        files={
                            "file": (file_path.name, handle, "application/octet-stream")
                        },
                    )
        except httpx.RequestError as exc:
            click.echo(f"Failed: {file_path.name} -> {exc}")
            continue

        if resp.status_code == 200:
            submitted.append(resp.json()["job_id"])
            click.echo(f"Submitted: {file_path.name}")
        else:
            click.echo(f"Failed: {file_path.name} -> {_format_error(resp)}")

    click.echo(f"\n{len(submitted)} jobs submitted. Use 'pipeline jobs' to track.")


@cli.command()
@click.option(
    "--output-root",
    default="output",
    show_default=True,
    type=click.Path(file_okay=False),
    help="Root directory for saved session results",
)
@click.pass_context
def interactive(ctx: click.Context, output_root: str) -> None:
    """Run a non-TUI interactive loop for path submissions."""
    client = ctx.obj.client
    _ensure_api_ready(client)
    session_dir = Path(output_root) / time.strftime("%Y%m%d_%H%M%S")
    session_dir.mkdir(parents=True, exist_ok=True)
    active_preset: Optional[str] = None

    click.echo(
        "Interactive mode ready. Enter a file/directory path, /preset, or /quit to exit."
    )
    while True:
        raw = click.prompt("Path", prompt_suffix=": ", type=str).strip()
        if raw == "/quit":
            click.echo("Goodbye.")
            return
        if not raw:
            continue
        if raw.startswith("/preset"):
            parts = raw.split(maxsplit=1)
            preset_arg = parts[1].strip() if len(parts) > 1 else ""
            if not preset_arg:
                names = _list_kie_template_names(client)
                if not names:
                    click.echo("No presets available")
                else:
                    click.echo("Available presets (* = active):")
                    for name in names:
                        marker = " *" if name == active_preset else ""
                        click.echo(f"- {name}{marker}")
                    click.echo("Use '/preset <name>' to set one, or '/preset none' to clear.")
                continue

            if preset_arg.lower() in {"none", "clear", "off"}:
                active_preset = None
                click.echo("Preset cleared.")
                continue

            names = _list_kie_template_names(client)
            if preset_arg not in names:
                click.echo(f"Unknown preset: {preset_arg}")
                continue
            active_preset = preset_arg
            click.echo(f"Preset set to: {active_preset}")
            continue

        requested_path = Path(raw).expanduser().resolve()
        if not requested_path.exists():
            click.echo(f"Path not found: {requested_path}")
            continue

        files = _collect_supported_files(requested_path)
        if not files:
            click.echo("No supported files found (.pdf/.png/.jpg/.jpeg/.tiff/.tif/.bmp).")
            continue

        for file_path in files:
            try:
                data: Dict[str, Any] = {}
                if active_preset:
                    data["kie_template"] = active_preset
                with file_path.open("rb") as handle:
                    resp = _request(
                        client,
                        "POST",
                        "/jobs",
                        data=data,
                        files={"file": (file_path.name, handle, "application/octet-stream")},
                    )
                job_id = resp.json()["job_id"]
                click.echo(f"Submitted job: {job_id} ({file_path})")
                while True:
                    status_resp = _request(client, "GET", f"/jobs/{job_id}")
                    job = status_resp.json()
                    status = job.get("status")
                    click.echo(f"{job_id} -> {status}")
                    if status in TERMINAL_STATUSES:
                        break
                    time.sleep(2.0)

                if status not in {"COMPLETED", "COMPLETED_PARTIAL"}:
                    click.echo(f"Skipping save for {file_path.name}: {status}")
                    continue

                results_resp = _request(client, "GET", f"/jobs/{job_id}/results")
                out_dir = _result_output_dir(session_dir, requested_path, file_path)
                _save_result_payload(out_dir, results_resp.json())
                click.echo(f"Saved: {out_dir}")
            except click.ClickException as exc:
                click.echo(f"Failed: {file_path} -> {str(exc)}")


cli.add_command(server)


if __name__ == "__main__":
    cli()
