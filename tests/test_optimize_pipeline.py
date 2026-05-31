from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.optimize_pipeline import (
    BatchMetrics,
    ComboResult,
    ParamCombo,
    DEFAULT_DET_BATCH_SIZES,
    DEFAULT_NUM_WORKERS,
    DEFAULT_REC_BATCH_SIZES,
    DEFAULT_REC_INF_WORKERS,
    build_param_grid,
    discover_documents,
    evaluate_combo,
    parse_args,
    rank_results,
    run_optimization,
    write_report,
)


class _FakeManager:
    def __init__(self, pipeline_preset, num_workers, db_path, queue_maxsize):
        self.pipeline_preset = pipeline_preset
        self.num_workers = num_workers
        self.db_path = db_path
        self.queue_maxsize = queue_maxsize
        self.started = False
        self.stopped = False
        self.config = {
            "ocr": SimpleNamespace(
                det_batch_size=0,
                rec_batch_size=0,
                rec_inference_workers=0,
            ),
            "pipeline": SimpleNamespace(use_key_info_extraction=True),
        }

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True


def _metrics(
    run_index: int,
    docs_success: int,
    docs_failed: int,
    elapsed_seconds: float = 2.0,
) -> BatchMetrics:
    docs_total = docs_success + docs_failed
    return BatchMetrics(
        run_index=run_index,
        docs_total=docs_total,
        docs_success=docs_success,
        docs_failed=docs_failed,
        elapsed_seconds=elapsed_seconds,
        docs_per_sec=(docs_success / elapsed_seconds) if elapsed_seconds > 0 else 0.0,
        status_counts={},
    )


def _create_pdf_set(tmp_path: Path, count: int) -> Path:
    input_dir = tmp_path / "docs"
    input_dir.mkdir(parents=True, exist_ok=True)
    for i in range(1, count + 1):
        (input_dir / f"{i}.pdf").write_bytes(b"%PDF-1.4 test")
    return input_dir


def _default_args_namespace(input_dir: Path, report_path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        input_dir=str(input_dir),
        preset="high_quality",
        min_docs=10,
        poll_interval=0.01,
        job_timeout_seconds=10.0,
        top_k=10,
        report_path=str(report_path),
        warmup_runs=1,
        warmup_docs=2,
        measured_runs=1,
        num_workers_values=[1, 2, 4],
        det_batch_values=[2, 4, 6],
        rec_batch_values=[4, 6, 10],
        rec_inf_workers_values=[1, 2, 4],
        num_workers_values_raw=None,
        det_batch_values_raw=None,
        rec_batch_values_raw=None,
        rec_inf_workers_values_raw=None,
    )


def test_default_grid_has_81_combinations():
    grid = build_param_grid(
        DEFAULT_NUM_WORKERS,
        DEFAULT_DET_BATCH_SIZES,
        DEFAULT_REC_BATCH_SIZES,
        DEFAULT_REC_INF_WORKERS,
    )
    assert len(grid) == 81


def test_discover_documents_enforces_minimum(tmp_path: Path):
    input_dir = _create_pdf_set(tmp_path, 9)
    with pytest.raises(ValueError, match="Need at least 10 PDF files"):
        discover_documents(input_dir, min_docs=10)


def test_parse_args_rejects_min_docs_less_than_10():
    with pytest.raises(ValueError, match="--min-docs must be >= 10"):
        parse_args(["--min-docs", "9"])


def test_failure_policy_disqualifies_combo(tmp_path: Path):
    docs = [tmp_path / f"{i}.pdf" for i in range(10)]
    combo = ParamCombo(1, 2, 4, 1)

    def fake_batch_runner(**kwargs):
        return _metrics(run_index=1, docs_success=9, docs_failed=1, elapsed_seconds=5.0)

    result = evaluate_combo(
        combo=combo,
        docs=docs,
        preset="high_quality",
        combo_dir=tmp_path / "run" / combo.combo_id(),
        queue_maxsize=100,
        warmup_runs=0,
        warmup_docs=0,
        measured_runs=1,
        poll_interval=0.01,
        timeout_seconds=5.0,
        manager_factory=_FakeManager,
        batch_runner=fake_batch_runner,
    )

    assert result.eligible is False
    assert result.reason == "disqualified_failed_or_timed_out_jobs"
    assert result.aggregate_docs_failed == 1


def test_rank_results_orders_by_eligibility_then_throughput():
    low = ComboResult(
        combo=ParamCombo(1, 2, 4, 1),
        eligible=True,
        reason=None,
        startup_error=None,
        measured_runs=[],
        aggregate_elapsed_seconds=10.0,
        aggregate_docs_success=10,
        aggregate_docs_failed=0,
        aggregate_docs_per_sec=1.0,
    )
    high = ComboResult(
        combo=ParamCombo(2, 4, 6, 2),
        eligible=True,
        reason=None,
        startup_error=None,
        measured_runs=[],
        aggregate_elapsed_seconds=10.0,
        aggregate_docs_success=20,
        aggregate_docs_failed=0,
        aggregate_docs_per_sec=2.0,
    )
    disqualified = ComboResult(
        combo=ParamCombo(4, 6, 10, 4),
        eligible=False,
        reason="disqualified_failed_or_timed_out_jobs",
        startup_error=None,
        measured_runs=[],
        aggregate_elapsed_seconds=10.0,
        aggregate_docs_success=50,
        aggregate_docs_failed=1,
        aggregate_docs_per_sec=5.0,
    )

    ranked = rank_results([low, disqualified, high])
    assert ranked[0] is high
    assert ranked[1] is low
    assert ranked[2] is disqualified


def test_report_file_contains_winner_section(tmp_path: Path):
    input_dir = _create_pdf_set(tmp_path, 10)
    report_path = tmp_path / "report.txt"
    args = _default_args_namespace(input_dir=input_dir, report_path=report_path)
    grid = [ParamCombo(1, 2, 4, 1)]
    results = [
        ComboResult(
            combo=grid[0],
            eligible=True,
            reason=None,
            startup_error=None,
            measured_runs=[_metrics(1, 10, 0, 4.0)],
            aggregate_elapsed_seconds=4.0,
            aggregate_docs_success=10,
            aggregate_docs_failed=0,
            aggregate_docs_per_sec=2.5,
        )
    ]
    docs = sorted(input_dir.glob("*.pdf"))

    write_report(
        report_path=report_path,
        run_id="run123",
        started_at=datetime.now(),
        ended_at=datetime.now(),
        args=args,
        docs=docs,
        grid=grid,
        results=results,
    )

    content = report_path.read_text(encoding="utf-8")
    assert "Winning Parameters" in content
    assert "No configuration has been applied automatically." in content


def test_smoke_single_combo_end_to_end_with_report(tmp_path: Path):
    input_dir = _create_pdf_set(tmp_path, 10)
    report_path = tmp_path / "smoke_report.txt"
    args = parse_args(
        [
            "--input-dir",
            str(input_dir),
            "--report-path",
            str(report_path),
            "--num-workers-values",
            "1",
            "--det-batch-values",
            "2",
            "--rec-batch-values",
            "4",
            "--rec-inf-workers-values",
            "1",
            "--warmup-runs",
            "0",
            "--warmup-docs",
            "0",
            "--measured-runs",
            "1",
            "--poll-interval",
            "0.01",
        ]
    )

    def fake_batch_runner(**kwargs):
        return _metrics(run_index=kwargs["run_index"], docs_success=10, docs_failed=0, elapsed_seconds=2.0)

    results, output_report = run_optimization(
        args=args,
        manager_factory=_FakeManager,
        batch_runner=fake_batch_runner,
    )

    assert len(results) == 1
    assert results[0].eligible is True
    assert output_report == report_path
    assert report_path.exists()


def test_startup_failure_is_captured_and_run_continues(tmp_path: Path):
    input_dir = _create_pdf_set(tmp_path, 10)
    report_path = tmp_path / "startup_failure_report.txt"
    args = parse_args(
        [
            "--input-dir",
            str(input_dir),
            "--report-path",
            str(report_path),
            "--num-workers-values",
            "1,2",
            "--det-batch-values",
            "2",
            "--rec-batch-values",
            "4",
            "--rec-inf-workers-values",
            "1",
            "--warmup-runs",
            "0",
            "--warmup-docs",
            "0",
            "--measured-runs",
            "1",
            "--poll-interval",
            "0.01",
        ]
    )

    def manager_factory(**kwargs):
        if kwargs["num_workers"] == 2:
            raise RuntimeError("simulated startup failure")
        return _FakeManager(**kwargs)

    def fake_batch_runner(**kwargs):
        return _metrics(run_index=1, docs_success=10, docs_failed=0, elapsed_seconds=2.0)

    results, _ = run_optimization(
        args=args,
        manager_factory=manager_factory,
        batch_runner=fake_batch_runner,
    )

    assert len(results) == 2
    assert any(r.eligible for r in results)
    failed = [r for r in results if not r.eligible]
    assert failed
    assert any(r.startup_error is not None for r in failed)


def test_timeout_disqualifies_combo_and_continues(tmp_path: Path):
    input_dir = _create_pdf_set(tmp_path, 10)
    report_path = tmp_path / "timeout_report.txt"
    args = parse_args(
        [
            "--input-dir",
            str(input_dir),
            "--report-path",
            str(report_path),
            "--num-workers-values",
            "1,2",
            "--det-batch-values",
            "2",
            "--rec-batch-values",
            "4",
            "--rec-inf-workers-values",
            "1",
            "--warmup-runs",
            "0",
            "--warmup-docs",
            "0",
            "--measured-runs",
            "1",
            "--poll-interval",
            "0.01",
        ]
    )

    def fake_batch_runner(**kwargs):
        manager = kwargs["manager"]
        if manager.num_workers == 2:
            return _metrics(run_index=1, docs_success=8, docs_failed=2, elapsed_seconds=4.0)
        return _metrics(run_index=1, docs_success=10, docs_failed=0, elapsed_seconds=2.0)

    results, _ = run_optimization(
        args=args,
        manager_factory=_FakeManager,
        batch_runner=fake_batch_runner,
    )

    assert len(results) == 2
    assert any(r.eligible for r in results)
    assert any(
        (not r.eligible and r.reason == "disqualified_failed_or_timed_out_jobs")
        for r in results
    )


def test_keyboard_interrupt_stops_manager(tmp_path: Path):
    docs = [tmp_path / f"{i}.pdf" for i in range(10)]
    holder = {}

    def manager_factory(**kwargs):
        manager = _FakeManager(**kwargs)
        holder["manager"] = manager
        return manager

    def interrupting_batch_runner(**kwargs):
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        evaluate_combo(
            combo=ParamCombo(1, 2, 4, 1),
            docs=docs,
            preset="high_quality",
            combo_dir=tmp_path / "combo",
            queue_maxsize=100,
            warmup_runs=0,
            warmup_docs=0,
            measured_runs=1,
            poll_interval=0.01,
            timeout_seconds=10.0,
            manager_factory=manager_factory,
            batch_runner=interrupting_batch_runner,
        )

    assert holder["manager"].stopped is True


def test_warmup_uses_subset_docs_not_full_set(tmp_path: Path):
    docs = [tmp_path / f"{i}.pdf" for i in range(10)]
    combo = ParamCombo(1, 2, 4, 1)
    call_docs_counts = []

    def recording_batch_runner(**kwargs):
        call_docs_counts.append(len(kwargs["docs"]))
        return _metrics(run_index=kwargs["run_index"], docs_success=len(kwargs["docs"]), docs_failed=0, elapsed_seconds=1.0)

    result = evaluate_combo(
        combo=combo,
        docs=docs,
        preset="high_quality",
        combo_dir=tmp_path / "subset_run",
        queue_maxsize=100,
        warmup_runs=1,
        warmup_docs=2,
        measured_runs=1,
        poll_interval=0.01,
        timeout_seconds=5.0,
        manager_factory=_FakeManager,
        batch_runner=recording_batch_runner,
    )

    assert result.eligible is True
    # first call is warmup, second call is measured
    assert call_docs_counts == [2, 10]


def test_warmup_uses_at_least_one_doc_per_worker(tmp_path: Path):
    docs = [tmp_path / f"{i}.pdf" for i in range(10)]
    combo = ParamCombo(4, 2, 4, 1)
    call_docs_counts = []

    def recording_batch_runner(**kwargs):
        call_docs_counts.append(len(kwargs["docs"]))
        return _metrics(
            run_index=kwargs["run_index"],
            docs_success=len(kwargs["docs"]),
            docs_failed=0,
            elapsed_seconds=1.0,
        )

    result = evaluate_combo(
        combo=combo,
        docs=docs,
        preset="high_quality",
        combo_dir=tmp_path / "per_worker_warmup_run",
        queue_maxsize=100,
        warmup_runs=1,
        warmup_docs=2,
        measured_runs=1,
        poll_interval=0.01,
        timeout_seconds=5.0,
        manager_factory=_FakeManager,
        batch_runner=recording_batch_runner,
    )

    assert result.eligible is True
    # warmup should use max(warmup_docs=2, num_workers=4) = 4 docs
    assert call_docs_counts == [4, 10]
