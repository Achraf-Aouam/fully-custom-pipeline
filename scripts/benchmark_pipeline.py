#!/usr/bin/env python
"""
Direct pipeline benchmark: measures wall-clock time per document.
Usage:
    python scripts/benchmark_pipeline.py --input-dir "input/VEHICLE/SAMPLEVIN00000001" --label baseline
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config_loader import ConfigLoader


def run_benchmark(input_dir: str, output_label: str, preset: str) -> Path:
    docs = sorted(
        p for p in Path(input_dir).iterdir()
        if p.is_file() and p.suffix.lower() == ".pdf"
    )
    if not docs:
        print(f"ERROR: No PDF files found in {input_dir}")
        sys.exit(1)

    print(f"Found {len(docs)} documents in {input_dir}")

    # Load configuration and build pipeline
    config = ConfigLoader.load_preset(preset)
    # Disable KIE + visualizations + intermediates for pure throughput measurement
    config["pipeline"].use_key_info_extraction = False
    config["pipeline"].save_visualizations = False
    config["pipeline"].save_intermediates = False

    from pipeline.core.enhanced_core import EnhancedPipeline
    pipeline = EnhancedPipeline(config)

    output_base = PROJECT_ROOT / "output" / f"benchmark_{output_label}"
    output_base.mkdir(parents=True, exist_ok=True)

    per_doc_times: list[tuple[str, float, bool]] = []

    overall_start = time.perf_counter()
    for idx, doc in enumerate(docs, 1):
        doc_output = output_base / f"doc_{idx:03d}_{doc.stem}"
        doc_output.mkdir(parents=True, exist_ok=True)

        print(f"[{idx}/{len(docs)}] Processing {doc.name} ... ", end="", flush=True)
        doc_start = time.perf_counter()
        try:
            pipeline.process_document(str(doc), str(doc_output))
            doc_elapsed = time.perf_counter() - doc_start
            per_doc_times.append((doc.name, doc_elapsed, True))
            print(f"done in {doc_elapsed:.2f}s")
        except Exception as e:
            doc_elapsed = time.perf_counter() - doc_start
            per_doc_times.append((doc.name, doc_elapsed, False))
            print(f"FAILED after {doc_elapsed:.2f}s — {e}")

    overall_elapsed = time.perf_counter() - overall_start

    # Write report
    report_path = PROJECT_ROOT / "output" / f"{output_label}_benchmark.txt"
    lines = [
        f"Pipeline Benchmark Report — {output_label}",
        "=" * 60,
        f"Date: {datetime.now().isoformat()}",
        f"Preset: {preset}",
        f"Input: {Path(input_dir).resolve()}",
        f"Documents: {len(docs)}",
        "",
        "Per-Document Timings",
        "-" * 40,
    ]
    for name, elapsed, ok in per_doc_times:
        status = "OK" if ok else "FAIL"
        lines.append(f"  {name:50s}  {elapsed:8.2f}s  [{status}]")

    successes = [t for _, t, ok in per_doc_times if ok]
    lines.append("")
    lines.append("Summary")
    lines.append("-" * 40)
    lines.append(f"  Total wall-clock time:     {overall_elapsed:.2f}s")
    lines.append(f"  Successful docs:           {len(successes)}/{len(docs)}")
    if successes:
        avg = sum(successes) / len(successes)
        lines.append(f"  Avg time per doc:          {avg:.2f}s")
        lines.append(f"  Docs per second:           {len(successes)/overall_elapsed:.4f}")
    lines.append("")

    report_text = "\n".join(lines) + "\n"
    report_path.write_text(report_text, encoding="utf-8")
    print(f"\nReport saved to: {report_path.resolve()}")
    print(report_text)
    return report_path


def main():
    parser = argparse.ArgumentParser(description="Benchmark the pipeline on a set of PDFs.")
    parser.add_argument("--input-dir", required=True, help="Directory with PDF files")
    parser.add_argument("--label", default="run", help="Label for this benchmark (e.g. baseline, optimized)")
    parser.add_argument("--preset", default="high_quality", help="Pipeline preset to use")
    args = parser.parse_args()
    run_benchmark(args.input_dir, args.label, args.preset)


if __name__ == "__main__":
    main()
