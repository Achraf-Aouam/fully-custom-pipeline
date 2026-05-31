#!/usr/bin/env python
"""
Standalone throughput optimizer for multi-document pipeline benchmarking.

This script sweeps a parameter grid, benchmarks throughput on 10+ documents,
and reports the best configuration without applying any config changes.
"""

from __future__ import annotations

import argparse
import itertools
import socket
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

# Add project root to path for local imports when script is run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.core.job_store import JobStatus
from pipeline.core.pipeline_manager import PipelineManager


DEFAULT_NUM_WORKERS = [1, 2, 4]
DEFAULT_DET_BATCH_SIZES = [2, 4, 6]
DEFAULT_REC_BATCH_SIZES = [4, 6, 10]
DEFAULT_REC_INF_WORKERS = [1, 2, 4]

TERMINAL_STATUSES = {
    JobStatus.COMPLETED.value,
    JobStatus.COMPLETED_PARTIAL.value,
    JobStatus.FAILED.value,
    JobStatus.TIMED_OUT.value,
    JobStatus.INTERRUPTED.value,
}

SUCCESS_STATUSES = {JobStatus.COMPLETED.value}


@dataclass(frozen=True)
class ParamCombo:
    num_workers: int
    det_batch_size: int
    rec_batch_size: int
    rec_inference_workers: int

    def combo_id(self) -> str:
        return (
            f"w{self.num_workers}"
            f"_det{self.det_batch_size}"
            f"_rec{self.rec_batch_size}"
            f"_riw{self.rec_inference_workers}"
        )


@dataclass
class BatchMetrics:
    run_index: int
    docs_total: int
    docs_success: int
    docs_failed: int
    elapsed_seconds: float
    docs_per_sec: float
    status_counts: Dict[str, int]


@dataclass
class ComboResult:
    combo: ParamCombo
    eligible: bool
    reason: Optional[str]
    startup_error: Optional[str]
    measured_runs: List[BatchMetrics]
    aggregate_elapsed_seconds: float
    aggregate_docs_success: int
    aggregate_docs_failed: int
    aggregate_docs_per_sec: float


def _parse_positive_int_list(raw: Optional[str], default: Sequence[int]) -> List[int]:
    if raw is None:
        return list(default)
    values: List[int] = []
    seen = set()
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        value = int(token)
        if value <= 0:
            raise ValueError(f"All values must be > 0, got: {value}")
        if value not in seen:
            seen.add(value)
            values.append(value)
    if not values:
        raise ValueError("At least one integer value is required.")
    return values


def build_param_grid(
    num_workers_values: Sequence[int],
    det_batch_values: Sequence[int],
    rec_batch_values: Sequence[int],
    rec_inf_worker_values: Sequence[int],
) -> List[ParamCombo]:
    combos = []
    for values in itertools.product(
        num_workers_values,
        det_batch_values,
        rec_batch_values,
        rec_inf_worker_values,
    ):
        combos.append(
            ParamCombo(
                num_workers=values[0],
                det_batch_size=values[1],
                rec_batch_size=values[2],
                rec_inference_workers=values[3],
            )
        )
    return combos


def discover_documents(input_dir: Path, min_docs: int) -> List[Path]:
    if min_docs < 10:
        raise ValueError("--min-docs must be >= 10 for this optimizer.")
    if not input_dir.exists() or not input_dir.is_dir():
        raise ValueError(f"Input directory not found: {input_dir}")

    docs = sorted(
        p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"
    )
    if len(docs) < min_docs:
        raise ValueError(
            f"Need at least {min_docs} PDF files in {input_dir}. Found: {len(docs)}"
        )
    return docs


def _safe_name(value: str) -> str:
    sanitized = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in value)
    return sanitized.strip("_") or "doc"


def _run_batch(
    manager: PipelineManager,
    docs: Sequence[Path],
    combo_dir: Path,
    phase: str,
    run_index: int,
    poll_interval: float,
    timeout_seconds: float,
) -> BatchMetrics:
    phase_dir = combo_dir / f"{phase}_{run_index:02d}"
    phase_dir.mkdir(parents=True, exist_ok=True)

    job_ids: List[str] = []
    for idx, doc in enumerate(docs, start=1):
        doc_dir = phase_dir / f"doc_{idx:03d}_{_safe_name(doc.stem)}"
        doc_dir.mkdir(parents=True, exist_ok=True)
        job_id = manager.dispatcher.submit(
            input_path=str(doc),
            output_dir=str(doc_dir),
            source="optimizer",
        )
        job_ids.append(job_id)

    start = time.perf_counter()
    deadline = start + timeout_seconds
    pending = set(job_ids)
    final_status: Dict[str, str] = {}

    while pending:
        now = time.perf_counter()
        if now >= deadline:
            for job_id in pending:
                final_status[job_id] = JobStatus.TIMED_OUT.value
            pending.clear()
            break

        for job_id in list(pending):
            job = manager.job_store.get_job(job_id)
            if not job:
                continue
            status = job.status.value
            if status in TERMINAL_STATUSES:
                final_status[job_id] = status
                pending.remove(job_id)

        if pending:
            time.sleep(poll_interval)

    elapsed = max(0.0, time.perf_counter() - start)

    status_counts: Dict[str, int] = {}
    for status in final_status.values():
        status_counts[status] = status_counts.get(status, 0) + 1

    docs_total = len(job_ids)
    docs_success = sum(
        1 for job_id in job_ids if final_status.get(job_id) in SUCCESS_STATUSES
    )
    docs_failed = docs_total - docs_success
    docs_per_sec = (docs_success / elapsed) if elapsed > 0 else 0.0

    return BatchMetrics(
        run_index=run_index,
        docs_total=docs_total,
        docs_success=docs_success,
        docs_failed=docs_failed,
        elapsed_seconds=elapsed,
        docs_per_sec=docs_per_sec,
        status_counts=status_counts,
    )


def evaluate_combo(
    combo: ParamCombo,
    docs: Sequence[Path],
    preset: str,
    combo_dir: Path,
    queue_maxsize: int,
    warmup_runs: int,
    warmup_docs: int,
    measured_runs: int,
    poll_interval: float,
    timeout_seconds: float,
    manager_factory: Callable[..., PipelineManager] = PipelineManager,
    batch_runner: Callable[..., BatchMetrics] = _run_batch,
) -> ComboResult:
    combo_dir.mkdir(parents=True, exist_ok=True)

    measured_metrics: List[BatchMetrics] = []
    startup_error: Optional[str] = None
    manager: Optional[PipelineManager] = None

    try:
        manager = manager_factory(
            pipeline_preset=preset,
            num_workers=combo.num_workers,
            db_path=str(combo_dir / "jobs.db"),
            queue_maxsize=queue_maxsize,
        )

        # Apply optimization parameters in memory only.
        manager.config["ocr"].det_batch_size = combo.det_batch_size
        manager.config["ocr"].rec_batch_size = combo.rec_batch_size
        manager.config["ocr"].rec_inference_workers = combo.rec_inference_workers
        manager.config["pipeline"].use_key_info_extraction = False
        manager.config["pipeline"].save_visualizations = False
        manager.config["pipeline"].save_intermediates = False

        manager.start()

        effective_warmup_docs = min(
            len(docs),
            max(0, warmup_docs, combo.num_workers),
        )
        warmup_docs_slice = list(docs[:effective_warmup_docs])
        for warmup_idx in range(1, warmup_runs + 1):
            if warmup_docs_slice:
                _ = batch_runner(
                    manager=manager,
                    docs=warmup_docs_slice,
                    combo_dir=combo_dir,
                    phase="warmup",
                    run_index=warmup_idx,
                    poll_interval=poll_interval,
                    timeout_seconds=timeout_seconds,
                )

        for measured_idx in range(1, measured_runs + 1):
            metrics = batch_runner(
                manager=manager,
                docs=docs,
                combo_dir=combo_dir,
                phase="measured",
                run_index=measured_idx,
                poll_interval=poll_interval,
                timeout_seconds=timeout_seconds,
            )
            measured_metrics.append(metrics)

    except Exception as exc:
        startup_error = f"{type(exc).__name__}: {exc}"
    finally:
        if manager is not None:
            try:
                manager.stop()
            except Exception:
                pass

    if startup_error:
        return ComboResult(
            combo=combo,
            eligible=False,
            reason="startup_or_runtime_error",
            startup_error=startup_error,
            measured_runs=measured_metrics,
            aggregate_elapsed_seconds=0.0,
            aggregate_docs_success=0,
            aggregate_docs_failed=0,
            aggregate_docs_per_sec=0.0,
        )

    if not measured_metrics:
        return ComboResult(
            combo=combo,
            eligible=False,
            reason="no_measured_runs",
            startup_error=None,
            measured_runs=[],
            aggregate_elapsed_seconds=0.0,
            aggregate_docs_success=0,
            aggregate_docs_failed=0,
            aggregate_docs_per_sec=0.0,
        )

    aggregate_elapsed = sum(m.elapsed_seconds for m in measured_metrics)
    aggregate_success = sum(m.docs_success for m in measured_metrics)
    aggregate_failed = sum(m.docs_failed for m in measured_metrics)
    aggregate_dps = (aggregate_success / aggregate_elapsed) if aggregate_elapsed > 0 else 0.0

    eligible = aggregate_failed == 0
    reason = None if eligible else "disqualified_failed_or_timed_out_jobs"

    return ComboResult(
        combo=combo,
        eligible=eligible,
        reason=reason,
        startup_error=None,
        measured_runs=measured_metrics,
        aggregate_elapsed_seconds=aggregate_elapsed,
        aggregate_docs_success=aggregate_success,
        aggregate_docs_failed=aggregate_failed,
        aggregate_docs_per_sec=aggregate_dps,
    )


def rank_results(results: Sequence[ComboResult]) -> List[ComboResult]:
    return sorted(
        results,
        key=lambda r: (
            1 if r.eligible else 0,
            r.aggregate_docs_per_sec,
        ),
        reverse=True,
    )


def _build_repro_command(args: argparse.Namespace) -> str:
    parts = [
        "python scripts/optimize_pipeline.py",
        f'--input-dir "{args.input_dir}"',
        f"--preset {args.preset}",
        f"--min-docs {args.min_docs}",
        f"--poll-interval {args.poll_interval}",
        f"--job-timeout-seconds {args.job_timeout_seconds}",
        f"--top-k {args.top_k}",
        f"--warmup-runs {args.warmup_runs}",
        f"--warmup-docs {args.warmup_docs}",
        f"--measured-runs {args.measured_runs}",
    ]
    if args.num_workers_values_raw is not None:
        parts.append(f'--num-workers-values "{args.num_workers_values_raw}"')
    if args.det_batch_values_raw is not None:
        parts.append(f'--det-batch-values "{args.det_batch_values_raw}"')
    if args.rec_batch_values_raw is not None:
        parts.append(f'--rec-batch-values "{args.rec_batch_values_raw}"')
    if args.rec_inf_workers_values_raw is not None:
        parts.append(
            f'--rec-inf-workers-values "{args.rec_inf_workers_values_raw}"'
        )
    return " ".join(parts)


def write_report(
    report_path: Path,
    run_id: str,
    started_at: datetime,
    ended_at: datetime,
    args: argparse.Namespace,
    docs: Sequence[Path],
    grid: Sequence[ParamCombo],
    results: Sequence[ComboResult],
) -> None:
    ranked = rank_results(results)
    eligible = [r for r in ranked if r.eligible]
    disqualified = [r for r in ranked if not r.eligible]
    winner = eligible[0] if eligible else None

    lines: List[str] = []
    lines.append("Pipeline Throughput Optimization Report")
    lines.append("=" * 42)
    lines.append("")
    lines.append(f"Run ID: {run_id}")
    lines.append(f"Host: {socket.gethostname()}")
    lines.append(f"Started at: {started_at.isoformat()}")
    lines.append(f"Ended at: {ended_at.isoformat()}")
    lines.append(f"Preset: {args.preset}")
    lines.append(f"Input directory: {Path(args.input_dir).resolve()}")
    lines.append(f"Documents: {len(docs)}")
    lines.append(f"Grid size: {len(grid)} combos")
    lines.append(f"Warm-up runs: {args.warmup_runs}")
    lines.append(
        "Warm-up docs per run: "
        f"base={args.warmup_docs}, effective=max(base, num_workers)"
    )
    lines.append(f"Measured runs: {args.measured_runs}")
    lines.append("")
    lines.append("Search Space")
    lines.append("-" * 12)
    lines.append(f"num_workers: {args.num_workers_values}")
    lines.append(f"det_batch_size: {args.det_batch_values}")
    lines.append(f"rec_batch_size: {args.rec_batch_values}")
    lines.append(f"rec_inference_workers: {args.rec_inf_workers_values}")
    lines.append("")
    lines.append("Top Configurations")
    lines.append("-" * 18)
    if eligible:
        for idx, result in enumerate(eligible[: args.top_k], start=1):
            c = result.combo
            lines.append(
                f"{idx}. {c.combo_id()} | docs/sec={result.aggregate_docs_per_sec:.4f} "
                f"| sec/doc={(result.aggregate_elapsed_seconds / result.aggregate_docs_success):.4f} "
                f"| success={result.aggregate_docs_success} "
                f"| failed={result.aggregate_docs_failed} "
                f"| elapsed={result.aggregate_elapsed_seconds:.2f}s"
            )
    else:
        lines.append("No eligible configurations found.")
    lines.append("")
    lines.append("All Configurations")
    lines.append("-" * 18)
    for result in ranked:
        c = result.combo
        status = "ELIGIBLE" if result.eligible else f"DISQUALIFIED ({result.reason})"
        if result.startup_error:
            status = f"DISQUALIFIED ({result.startup_error})"
        sec_per_doc = (
            result.aggregate_elapsed_seconds / result.aggregate_docs_success
            if result.aggregate_docs_success > 0
            else float("inf")
        )
        lines.append(
            f"{c.combo_id()} | {status} | docs/sec={result.aggregate_docs_per_sec:.4f} "
            f"| sec/doc={sec_per_doc:.4f} "
            f"| success={result.aggregate_docs_success} | failed={result.aggregate_docs_failed}"
        )
    lines.append("")
    lines.append("Disqualified Configurations")
    lines.append("-" * 26)
    if disqualified:
        for result in disqualified:
            c = result.combo
            reason = result.startup_error or result.reason or "unknown"
            lines.append(f"- {c.combo_id()}: {reason}")
    else:
        lines.append("None")
    lines.append("")
    lines.append("Winning Parameters")
    lines.append("-" * 18)
    if winner:
        c = winner.combo
        lines.append(f"num_workers={c.num_workers}")
        lines.append(f"det_batch_size={c.det_batch_size}")
        lines.append(f"rec_batch_size={c.rec_batch_size}")
        lines.append(f"rec_inference_workers={c.rec_inference_workers}")
        lines.append(f"throughput_docs_per_sec={winner.aggregate_docs_per_sec:.4f}")
        lines.append(
            f"throughput_seconds_per_doc="
            f"{(winner.aggregate_elapsed_seconds / winner.aggregate_docs_success):.4f}"
        )
    else:
        lines.append("No winner (all configs disqualified).")
    lines.append("")
    lines.append("Reproducible Command")
    lines.append("-" * 18)
    lines.append(_build_repro_command(args))
    lines.append("")
    lines.append("No configuration has been applied automatically.")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser(
        description="Benchmark pipeline throughput and report best batching/worker params.",
    )
    parser.add_argument("--input-dir", default="input/logistics")
    parser.add_argument("--preset", default="high_quality")
    parser.add_argument("--min-docs", type=int, default=10)
    parser.add_argument("--poll-interval", type=float, default=1.0)
    parser.add_argument("--job-timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--report-path",
        default=f"output/optimization_report_{timestamp}.txt",
    )
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--warmup-docs", type=int, default=2)
    parser.add_argument("--measured-runs", type=int, default=1)
    parser.add_argument("--num-workers-values", default=None)
    parser.add_argument("--det-batch-values", default=None)
    parser.add_argument("--rec-batch-values", default=None)
    parser.add_argument("--rec-inf-workers-values", default=None)

    args = parser.parse_args(argv)

    if args.min_docs < 10:
        raise ValueError("--min-docs must be >= 10.")
    if args.poll_interval <= 0:
        raise ValueError("--poll-interval must be > 0.")
    if args.job_timeout_seconds <= 0:
        raise ValueError("--job-timeout-seconds must be > 0.")
    if args.top_k < 1:
        raise ValueError("--top-k must be >= 1.")
    if args.warmup_runs < 0:
        raise ValueError("--warmup-runs must be >= 0.")
    if args.warmup_docs < 0:
        raise ValueError("--warmup-docs must be >= 0.")
    if args.measured_runs < 1:
        raise ValueError("--measured-runs must be >= 1.")

    args.num_workers_values_raw = args.num_workers_values
    args.det_batch_values_raw = args.det_batch_values
    args.rec_batch_values_raw = args.rec_batch_values
    args.rec_inf_workers_values_raw = args.rec_inf_workers_values

    args.num_workers_values = _parse_positive_int_list(
        args.num_workers_values, DEFAULT_NUM_WORKERS
    )
    args.det_batch_values = _parse_positive_int_list(
        args.det_batch_values, DEFAULT_DET_BATCH_SIZES
    )
    args.rec_batch_values = _parse_positive_int_list(
        args.rec_batch_values, DEFAULT_REC_BATCH_SIZES
    )
    args.rec_inf_workers_values = _parse_positive_int_list(
        args.rec_inf_workers_values, DEFAULT_REC_INF_WORKERS
    )

    return args


def run_optimization(
    args: argparse.Namespace,
    manager_factory: Callable[..., PipelineManager] = PipelineManager,
    batch_runner: Callable[..., BatchMetrics] = _run_batch,
) -> tuple[List[ComboResult], Path]:
    started_at = datetime.now()
    run_id = started_at.strftime("%Y%m%d_%H%M%S")

    docs = discover_documents(Path(args.input_dir), args.min_docs)
    grid = build_param_grid(
        args.num_workers_values,
        args.det_batch_values,
        args.rec_batch_values,
        args.rec_inf_workers_values,
    )

    run_root = PROJECT_ROOT / "output" / "optimization_runs" / run_id
    run_root.mkdir(parents=True, exist_ok=True)

    queue_maxsize = max(100, len(docs) * 2)
    results: List[ComboResult] = []
    total = len(grid)

    print("=" * 70)
    print("Pipeline Throughput Optimizer")
    print("=" * 70)
    print(f"Run ID: {run_id}")
    print(f"Preset: {args.preset}")
    print(f"Documents: {len(docs)} from {Path(args.input_dir).resolve()}")
    print(f"Grid size: {total} combinations")
    print(
        "Warm-up runs: "
        f"{args.warmup_runs} (docs/run={args.warmup_docs}), "
        f"measured runs: {args.measured_runs}"
    )
    print("")

    for idx, combo in enumerate(grid, start=1):
        combo_dir = run_root / combo.combo_id()
        print(f"[{idx}/{total}] Evaluating {combo.combo_id()} ...")
        try:
            result = evaluate_combo(
                combo=combo,
                docs=docs,
                preset=args.preset,
                combo_dir=combo_dir,
                queue_maxsize=queue_maxsize,
                warmup_runs=args.warmup_runs,
                warmup_docs=args.warmup_docs,
                measured_runs=args.measured_runs,
                poll_interval=args.poll_interval,
                timeout_seconds=args.job_timeout_seconds,
                manager_factory=manager_factory,
                batch_runner=batch_runner,
            )
        except KeyboardInterrupt:
            print("")
            print("Keyboard interrupt received. Stopping benchmark loop.")
            break

        results.append(result)
        if result.eligible:
            print(
                f"  -> eligible | docs/sec={result.aggregate_docs_per_sec:.4f} "
                f"| failed={result.aggregate_docs_failed}"
            )
        else:
            reason = result.startup_error or result.reason or "disqualified"
            print(f"  -> disqualified | reason={reason}")

    ended_at = datetime.now()
    report_path = Path(args.report_path)
    write_report(
        report_path=report_path,
        run_id=run_id,
        started_at=started_at,
        ended_at=ended_at,
        args=args,
        docs=docs,
        grid=grid,
        results=results,
    )

    ranked = rank_results(results)
    eligible = [r for r in ranked if r.eligible]
    print("")
    print("=" * 70)
    print("Top Results")
    print("=" * 70)
    if eligible:
        for rank, result in enumerate(eligible[: args.top_k], start=1):
            c = result.combo
            print(
                f"{rank}. {c.combo_id()} | docs/sec={result.aggregate_docs_per_sec:.4f} "
                f"| sec/doc={(result.aggregate_elapsed_seconds / result.aggregate_docs_success):.4f} "
                f"| success={result.aggregate_docs_success} | failed={result.aggregate_docs_failed}"
            )
    else:
        print("No eligible configurations found.")
    print("")
    print(f"Report written to: {report_path.resolve()}")
    print("No configuration has been applied automatically.")
    return results, report_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        args = parse_args(argv)
        run_optimization(args)
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        return 130
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
