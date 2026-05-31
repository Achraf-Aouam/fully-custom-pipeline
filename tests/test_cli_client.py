import json

import httpx
from click.testing import CliRunner

import pipeline.cli_client as cli_client


def _patch_httpx_client(monkeypatch, transport):
    real_client = httpx.Client

    def _client_factory(*args, **kwargs):
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    monkeypatch.setattr(cli_client.httpx, "Client", _client_factory)


def test_submit_upload_no_wait(monkeypatch, tmp_path):
    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/jobs":
            return httpx.Response(
                200,
                json={"job_id": "job-123", "status": "PENDING", "queue_position": 1},
            )
        return httpx.Response(404, json={"detail": "not found"})

    transport = httpx.MockTransport(handler)
    _patch_httpx_client(monkeypatch, transport)

    file_path = tmp_path / "doc.txt"
    file_path.write_text("data", encoding="utf-8")

    runner = CliRunner()
    result = runner.invoke(
        cli_client.cli,
        ["submit", str(file_path), "--no-wait"],
    )

    assert result.exit_code == 0
    assert "Submitted job: job-123" in result.output
    assert "Queue position: 1" in result.output


def test_submit_with_kie_config(monkeypatch, tmp_path):
    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/jobs":
            return httpx.Response(200, json={"job_id": "job-456", "status": "PENDING"})
        return httpx.Response(404, json={"detail": "not found"})

    transport = httpx.MockTransport(handler)
    _patch_httpx_client(monkeypatch, transport)

    file_path = tmp_path / "doc.txt"
    file_path.write_text("data", encoding="utf-8")

    config_path = tmp_path / "kie.json"
    config_path.write_text(json.dumps({"system_prompt": "x"}), encoding="utf-8")

    runner = CliRunner()
    result = runner.invoke(
        cli_client.cli,
        [
            "submit",
            str(file_path),
            "--kie-config",
            str(config_path),
            "--no-wait",
        ],
    )

    assert result.exit_code == 0
    assert "Submitted job: job-456" in result.output


def test_submit_with_kie_template_and_webhook(monkeypatch, tmp_path):
    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/jobs":
            content = request.content or b""
            if b"kie_template" not in content:
                return httpx.Response(400, json={"detail": "missing kie_template"})
            if b"webhook_url" not in content:
                return httpx.Response(400, json={"detail": "missing webhook_url"})
            return httpx.Response(200, json={"job_id": "job-789"})
        return httpx.Response(404, json={"detail": "not found"})

    transport = httpx.MockTransport(handler)
    _patch_httpx_client(monkeypatch, transport)

    file_path = tmp_path / "doc.txt"
    file_path.write_text("data", encoding="utf-8")

    runner = CliRunner()
    result = runner.invoke(
        cli_client.cli,
        [
            "submit",
            str(file_path),
            "--kie-template",
            "invoice",
            "--webhook-url",
            "http://localhost/hook",
            "--no-wait",
        ],
    )

    assert result.exit_code == 0
    assert "Submitted job: job-789" in result.output


def test_submit_wait_polls_until_done(monkeypatch, tmp_path):
    calls = {"count": 0}

    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/jobs":
            return httpx.Response(200, json={"job_id": "job-999", "status": "PENDING"})
        if request.url.path == "/jobs/job-999":
            calls["count"] += 1
            if calls["count"] == 1:
                return httpx.Response(
                    200, json={"job_id": "job-999", "status": "PENDING"}
                )
            return httpx.Response(
                200, json={"job_id": "job-999", "status": "COMPLETED"}
            )
        return httpx.Response(404, json={"detail": "not found"})

    transport = httpx.MockTransport(handler)
    _patch_httpx_client(monkeypatch, transport)
    monkeypatch.setattr(cli_client.time, "sleep", lambda *_: None)

    file_path = tmp_path / "doc.txt"
    file_path.write_text("data", encoding="utf-8")

    runner = CliRunner()
    result = runner.invoke(cli_client.cli, ["submit", str(file_path), "--wait"])

    assert result.exit_code == 0
    assert "job-999 -> PENDING" in result.output
    assert "job-999 -> COMPLETED" in result.output


def test_submit_rejects_invalid_kie_config(monkeypatch, tmp_path):
    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        return httpx.Response(500, json={"detail": "unexpected"})

    transport = httpx.MockTransport(handler)
    _patch_httpx_client(monkeypatch, transport)

    file_path = tmp_path / "doc.txt"
    file_path.write_text("data", encoding="utf-8")

    config_path = tmp_path / "kie.json"
    config_path.write_text("{bad json", encoding="utf-8")

    runner = CliRunner()
    result = runner.invoke(
        cli_client.cli,
        [
            "submit",
            str(file_path),
            "--kie-config",
            str(config_path),
            "--no-wait",
        ],
    )

    assert result.exit_code != 0
    assert "KIE config is not valid JSON" in result.output


def test_status_not_found(monkeypatch):
    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/jobs/missing":
            return httpx.Response(404, json={"detail": "Job not found"})
        return httpx.Response(404, json={"detail": "not found"})

    transport = httpx.MockTransport(handler)
    _patch_httpx_client(monkeypatch, transport)

    runner = CliRunner()
    result = runner.invoke(cli_client.cli, ["status", "missing"])

    assert result.exit_code != 0
    assert "404" in result.output


def test_jobs_list(monkeypatch):
    payload = [
        {"job_id": "job-1", "status": "PENDING", "created_at": "t1"},
        {"job_id": "job-2", "status": "COMPLETED", "created_at": "t2"},
    ]

    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/jobs":
            return httpx.Response(200, json=payload)
        return httpx.Response(404, json={"detail": "not found"})

    transport = httpx.MockTransport(handler)
    _patch_httpx_client(monkeypatch, transport)

    runner = CliRunner()
    result = runner.invoke(cli_client.cli, ["jobs", "--limit", "2"])

    assert result.exit_code == 0
    assert "job-1 | PENDING" in result.output
    assert "job-2 | COMPLETED" in result.output


def test_jobs_list_with_status_filter(monkeypatch):
    payload = [
        {"job_id": "job-3", "status": "COMPLETED", "created_at": "t3"},
    ]

    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/jobs":
            status = request.url.params.get("status")
            if status != "COMPLETED":
                return httpx.Response(400, json={"detail": "missing status"})
            return httpx.Response(200, json=payload)
        return httpx.Response(404, json={"detail": "not found"})

    transport = httpx.MockTransport(handler)
    _patch_httpx_client(monkeypatch, transport)

    runner = CliRunner()
    result = runner.invoke(cli_client.cli, ["jobs", "--status", "COMPLETED"])

    assert result.exit_code == 0
    assert "job-3 | COMPLETED" in result.output


def test_queue_stats(monkeypatch):
    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/queue/stats":
            return httpx.Response(
                200,
                json={
                    "pending_count": 2,
                    "processing_count": 1,
                    "kie_running_count": 0,
                    "completed_count": 3,
                    "completed_partial_count": 0,
                    "failed_count": 0,
                    "interrupted_count": 0,
                    "timed_out_count": 0,
                    "avg_processing_time": 4.2,
                    "queue_capacity": 10,
                    "queue_utilization": 0.3,
                },
            )
        return httpx.Response(404, json={"detail": "not found"})

    transport = httpx.MockTransport(handler)
    _patch_httpx_client(monkeypatch, transport)

    runner = CliRunner()
    result = runner.invoke(cli_client.cli, ["queue"])

    assert result.exit_code == 0
    assert "Pending:" in result.output
    assert "Avg time:" in result.output


def test_templates_empty(monkeypatch):
    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/config/kie-templates":
            return httpx.Response(200, json=[])
        return httpx.Response(404, json={"detail": "not found"})

    transport = httpx.MockTransport(handler)
    _patch_httpx_client(monkeypatch, transport)

    runner = CliRunner()
    result = runner.invoke(cli_client.cli, ["templates"])

    assert result.exit_code == 0
    assert "No templates found" in result.output


def test_templates_non_empty(monkeypatch):
    templates = [{"name": "invoice", "description": "Invoice fields"}]

    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/config/kie-templates":
            return httpx.Response(200, json=templates)
        return httpx.Response(404, json={"detail": "not found"})

    transport = httpx.MockTransport(handler)
    _patch_httpx_client(monkeypatch, transport)

    runner = CliRunner()
    result = runner.invoke(cli_client.cli, ["templates"])

    assert result.exit_code == 0
    assert "- invoice: Invoice fields" in result.output


def test_batch_reports_failures(monkeypatch, tmp_path):
    counter = {"calls": 0}

    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/jobs":
            counter["calls"] += 1
            if counter["calls"] == 1:
                return httpx.Response(200, json={"job_id": "job-1"})
            return httpx.Response(503, json={"detail": "Queue full"})
        return httpx.Response(404, json={"detail": "not found"})

    transport = httpx.MockTransport(handler)
    _patch_httpx_client(monkeypatch, transport)

    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / "b.txt").write_text("b", encoding="utf-8")

    runner = CliRunner()
    result = runner.invoke(cli_client.cli, ["batch", str(tmp_path), "--no-recursive"])

    assert result.exit_code == 0
    assert "Submitted:" in result.output
    assert "Failed:" in result.output


def test_api_unreachable(monkeypatch, tmp_path):
    def handler(request):
        raise httpx.ConnectError("connect failed", request=request)

    transport = httpx.MockTransport(handler)
    _patch_httpx_client(monkeypatch, transport)

    file_path = tmp_path / "doc.txt"
    file_path.write_text("data", encoding="utf-8")

    runner = CliRunner()
    result = runner.invoke(
        cli_client.cli,
        ["submit", str(file_path), "--no-wait"],
    )

    assert result.exit_code != 0
    assert "API unreachable" in result.output


def test_interactive_single_file_saves_results(monkeypatch, tmp_path):
    calls = {"status_count": 0}

    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/jobs" and request.method == "POST":
            return httpx.Response(200, json={"job_id": "job-1"})
        if request.url.path == "/jobs/job-1":
            calls["status_count"] += 1
            status = "PENDING" if calls["status_count"] == 1 else "COMPLETED"
            return httpx.Response(200, json={"job_id": "job-1", "status": status})
        if request.url.path == "/jobs/job-1/results":
            return httpx.Response(
                200, json={"markdown": "# doc", "key_info": {"invoice_number": "123"}}
            )
        return httpx.Response(404, json={"detail": "not found"})

    transport = httpx.MockTransport(handler)
    _patch_httpx_client(monkeypatch, transport)
    monkeypatch.setattr(cli_client.time, "sleep", lambda *_: None)
    monkeypatch.setattr(cli_client.time, "strftime", lambda *_: "20260216_200000")
    monkeypatch.chdir(tmp_path)

    file_path = tmp_path / "doc.pdf"
    file_path.write_text("data", encoding="utf-8")

    runner = CliRunner()
    result = runner.invoke(cli_client.cli, ["interactive"], input=f"{file_path}\n/quit\n")

    assert result.exit_code == 0
    output_dir = tmp_path / "output" / "20260216_200000" / "doc.pdf"
    assert (output_dir / "document.md").read_text(encoding="utf-8") == "# doc"
    assert json.loads((output_dir / "result.json").read_text(encoding="utf-8")) == {
        "invoice_number": "123"
    }


def test_interactive_directory_recursively_saves_mirrored_results(monkeypatch, tmp_path):
    job_counter = {"count": 0}

    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/jobs" and request.method == "POST":
            job_counter["count"] += 1
            return httpx.Response(200, json={"job_id": f"job-{job_counter['count']}"})
        if request.url.path in {"/jobs/job-1", "/jobs/job-2"}:
            return httpx.Response(
                200, json={"job_id": request.url.path.split("/")[-1], "status": "COMPLETED"}
            )
        if request.url.path in {"/jobs/job-1/results", "/jobs/job-2/results"}:
            return httpx.Response(
                200,
                json={
                    "markdown": f"# {request.url.path}",
                    "key_info": {"job_id": request.url.path.split("/")[2]},
                },
            )
        return httpx.Response(404, json={"detail": "not found"})

    transport = httpx.MockTransport(handler)
    _patch_httpx_client(monkeypatch, transport)
    monkeypatch.setattr(cli_client.time, "sleep", lambda *_: None)
    monkeypatch.setattr(cli_client.time, "strftime", lambda *_: "20260216_200001")
    monkeypatch.chdir(tmp_path)

    source_dir = tmp_path / "docs"
    (source_dir / "nested").mkdir(parents=True)
    (source_dir / "nested" / "a.pdf").write_text("a", encoding="utf-8")
    (source_dir / "b.jpg").write_text("b", encoding="utf-8")
    (source_dir / "ignore.txt").write_text("x", encoding="utf-8")

    runner = CliRunner()
    result = runner.invoke(cli_client.cli, ["interactive"], input=f"{source_dir}\n/quit\n")

    assert result.exit_code == 0
    session_root = tmp_path / "output" / "20260216_200001" / "docs"
    assert (session_root / "nested" / "a.pdf" / "document.md").exists()
    assert (session_root / "b.jpg" / "result.json").exists()
    assert not (session_root / "ignore.txt").exists()


def test_interactive_preset_can_be_listed_and_applied(monkeypatch, tmp_path):
    captured = {"has_kie_template": False}

    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/config/kie-templates":
            return httpx.Response(200, json=[{"name": "invoice"}, {"name": "receipt"}])
        if request.url.path == "/jobs" and request.method == "POST":
            body = request.content or b""
            captured["has_kie_template"] = b'name="kie_template"' in body and b"invoice" in body
            return httpx.Response(200, json={"job_id": "job-preset"})
        if request.url.path == "/jobs/job-preset":
            return httpx.Response(200, json={"job_id": "job-preset", "status": "COMPLETED"})
        if request.url.path == "/jobs/job-preset/results":
            return httpx.Response(200, json={"markdown": "# ok", "key_info": {"a": 1}})
        return httpx.Response(404, json={"detail": "not found"})

    transport = httpx.MockTransport(handler)
    _patch_httpx_client(monkeypatch, transport)
    monkeypatch.setattr(cli_client.time, "sleep", lambda *_: None)
    monkeypatch.setattr(cli_client.time, "strftime", lambda *_: "20260216_200010")
    monkeypatch.chdir(tmp_path)

    file_path = tmp_path / "doc.pdf"
    file_path.write_text("data", encoding="utf-8")

    runner = CliRunner()
    result = runner.invoke(
        cli_client.cli,
        ["interactive"],
        input=f"/preset\n/preset invoice\n{file_path}\n/quit\n",
    )

    assert result.exit_code == 0
    assert "Available presets (* = active):" in result.output
    assert "Preset set to: invoice" in result.output
    assert captured["has_kie_template"] is True
