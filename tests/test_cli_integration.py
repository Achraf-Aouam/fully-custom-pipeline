import re

import httpx
from fastapi.testclient import TestClient
from click.testing import CliRunner

import pipeline.api.main as api_main
import pipeline.cli_client as cli_client
from pipeline.core.dispatcher import Dispatcher
from pipeline.core.job_store import JobStore, JobStatus
from pipeline.core.queue import InputQueue


class _StubWorkerPool:
    def health_check(self):
        return {"total": 1, "alive": 1, "dead_workers": []}


class _StubPipelineManager:
    def __init__(self, pipeline_preset, num_workers, db_path, queue_maxsize):
        self.job_store = JobStore(db_path)
        self._input_queue = InputQueue(maxsize=queue_maxsize)
        self.dispatcher = Dispatcher(self.job_store, self._input_queue)
        self.worker_pool = _StubWorkerPool()
        self._queue_maxsize = queue_maxsize

    def start(self):
        return None

    def stop(self):
        return None

    @property
    def queue_maxsize(self):
        return self._queue_maxsize


def _patch_cli_httpx(monkeypatch, transport):
    real_client = httpx.Client

    def _client_factory(*args, **kwargs):
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    monkeypatch.setattr(cli_client.httpx, "Client", _client_factory)


def _make_transport(api_client: TestClient) -> httpx.MockTransport:
    def handler(request):
        path = request.url.path
        if request.url.query:
            path = f"{path}?{request.url.query}"
        response = api_client.request(
            request.method,
            path,
            headers=request.headers,
            content=request.content,
        )
        return httpx.Response(
            status_code=response.status_code,
            headers=response.headers,
            content=response.content,
        )

    return httpx.MockTransport(handler)


def test_cli_submit_and_status_integration(monkeypatch, tmp_path):
    stub_manager = _StubPipelineManager(
        pipeline_preset="fast",
        num_workers=1,
        db_path=str(tmp_path / "jobs.db"),
        queue_maxsize=5,
    )
    monkeypatch.setattr(api_main, "pipeline_manager", stub_manager)

    api_client = TestClient(api_main.app)
    transport = _make_transport(api_client)
    _patch_cli_httpx(monkeypatch, transport)

    input_file = tmp_path / "doc.txt"
    input_file.write_text("data", encoding="utf-8")

    runner = CliRunner()
    submit_result = runner.invoke(
        cli_client.cli,
        [
            "submit",
            str(input_file),
            "--use-input-path",
            "--no-wait",
        ],
    )

    assert submit_result.exit_code == 0
    match = re.search(r"Submitted job: (.+)", submit_result.output)
    assert match is not None
    job_id = match.group(1).strip()

    status_result = runner.invoke(cli_client.cli, ["status", job_id])
    assert status_result.exit_code == 0
    assert job_id in status_result.output


def test_cli_jobs_and_queue_integration(monkeypatch, tmp_path):
    stub_manager = _StubPipelineManager(
        pipeline_preset="fast",
        num_workers=1,
        db_path=str(tmp_path / "jobs.db"),
        queue_maxsize=5,
    )
    job_id = stub_manager.job_store.create_job(
        input_path=str(tmp_path / "doc.txt"),
        output_dir=str(tmp_path / "out"),
        source="api",
    )
    stub_manager.job_store.update_status(job_id, JobStatus.COMPLETED)
    monkeypatch.setattr(api_main, "pipeline_manager", stub_manager)

    api_client = TestClient(api_main.app)
    transport = _make_transport(api_client)
    _patch_cli_httpx(monkeypatch, transport)

    runner = CliRunner()
    jobs_result = runner.invoke(cli_client.cli, ["jobs", "--limit", "5"])
    assert jobs_result.exit_code == 0
    assert job_id in jobs_result.output

    queue_result = runner.invoke(cli_client.cli, ["queue"])
    assert queue_result.exit_code == 0
    assert "Pending:" in queue_result.output


def test_cli_templates_integration(monkeypatch, tmp_path):
    stub_manager = _StubPipelineManager(
        pipeline_preset="fast",
        num_workers=1,
        db_path=str(tmp_path / "jobs.db"),
        queue_maxsize=5,
    )
    stub_manager.job_store.save_kie_template(
        name="invoice",
        description="Invoice fields",
        system_prompt="Extract invoice",
    )
    monkeypatch.setattr(api_main, "pipeline_manager", stub_manager)

    api_client = TestClient(api_main.app)
    transport = _make_transport(api_client)
    _patch_cli_httpx(monkeypatch, transport)

    runner = CliRunner()
    result = runner.invoke(cli_client.cli, ["templates"])
    assert result.exit_code == 0
    assert "invoice" in result.output
