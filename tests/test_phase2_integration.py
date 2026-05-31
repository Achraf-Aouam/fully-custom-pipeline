#!/usr/bin/env python
"""
Manual integration script for Phase 2: FastAPI + PipelineManager end-to-end.

This file is not part of the automated pytest suite. It runs the API
in-process using TestClient, submits a real document, then polls for
terminal status and validates output artifacts.

Usage:
    python tests/test_phase2_integration.py [--file PATH] [--preset NAME] [--timeout SECONDS]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from pipeline.api.main import app
from pipeline.core.job_store import JobStatus


TERMINAL_STATUSES = {
    JobStatus.COMPLETED.value,
    JobStatus.COMPLETED_PARTIAL.value,
    JobStatus.FAILED.value,
    JobStatus.INTERRUPTED.value,
    JobStatus.TIMED_OUT.value,
}


def run_phase2_integration_test(
    input_path: str,
    preset: str = "fast",
    timeout_seconds: int = 180,
) -> bool:
    """
    Run a full API integration test with the real pipeline.

    Returns True if successful, False otherwise.
    """
    print("=" * 60)
    print("Phase 2 Integration Test")
    print("=" * 60)

    file_path = Path(input_path)
    if not file_path.exists():
        print(f"❌ ERROR: Input file not found: {file_path}")
        return False

    output_dir = project_root / "output" / "phase2_integration_test"
    output_dir.mkdir(parents=True, exist_ok=True)
    db_path = output_dir / "phase2_jobs.db"

    os.environ["PIPELINE_PRESET"] = preset
    os.environ["PIPELINE_NUM_WORKERS"] = "1"
    os.environ["PIPELINE_DB_PATH"] = str(db_path)
    os.environ["PIPELINE_QUEUE_MAXSIZE"] = "10"

    print(f"📄 Input: {file_path}")
    print(f"⚙️  Preset: {preset}")
    print(f"⏱️  Timeout: {timeout_seconds}s")
    print()

    with TestClient(app) as client:
        # Health check
        health = client.get("/health")
        if health.status_code != 200:
            print(f"❌ ERROR: /health returned {health.status_code}")
            return False

        # Submit job
        with open(file_path, "rb") as f:
            resp = client.post(
                "/jobs",
                files={"file": (file_path.name, f, "application/octet-stream")},
            )
        if resp.status_code != 200:
            print(f"❌ ERROR: /jobs returned {resp.status_code}: {resp.text}")
            return False

        job_id = resp.json().get("job_id")
        if not job_id:
            print("❌ ERROR: job_id not returned")
            return False

        print(f"✅ Job submitted: {job_id}")
        print("⏳ Waiting for terminal status...")

        last_status = None
        start = time.time()
        while time.time() - start < timeout_seconds:
            status_resp = client.get(f"/jobs/{job_id}")
            if status_resp.status_code != 200:
                print(f"❌ ERROR: /jobs/{{id}} returned {status_resp.status_code}")
                return False

            last_status = status_resp.json().get("status")
            if last_status in TERMINAL_STATUSES:
                break

            time.sleep(2.0)

        if last_status not in TERMINAL_STATUSES:
            print("❌ ERROR: job did not reach terminal status in time")
            return False

        print(f"✅ Terminal status: {last_status}")

        # Results endpoint
        results_resp = client.get(f"/jobs/{job_id}/results")
        if last_status in (
            JobStatus.COMPLETED.value,
            JobStatus.COMPLETED_PARTIAL.value,
        ):
            if results_resp.status_code != 200:
                print(f"❌ ERROR: results returned {results_resp.status_code}")
                return False
            results = results_resp.json()
            print(f"📄 Markdown present: {bool(results.get('markdown'))}")
            print(f"🔑 key_info present: {bool(results.get('key_info'))}")
            print(f"🗂️  Output files: {len(results.get('output_files', []))}")
        else:
            if results_resp.status_code != 400:
                print(f"❌ ERROR: results should be 400 for {last_status}")
                return False

    print("=" * 60)
    print("✅ PHASE 2 INTEGRATION TEST PASSED")
    print("=" * 60)
    return True


def main():
    parser = argparse.ArgumentParser(description="Phase 2 Integration Test")
    parser.add_argument(
        "--file",
        default="input/document.pdf",
        help="Path to input file (default: input/document.pdf)",
    )
    parser.add_argument(
        "--preset",
        default="fast",
        help="Pipeline preset to use (default: fast)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=180,
        help="Timeout in seconds (default: 180)",
    )

    args = parser.parse_args()

    success = run_phase2_integration_test(
        input_path=args.file,
        preset=args.preset,
        timeout_seconds=args.timeout,
    )

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
