#!/usr/bin/env python
"""
Manual integration script for Phase 1: PipelineManager with real EnhancedPipeline.

This file is not part of the automated pytest suite. It validates that the
Phase 1 architecture works end-to-end with actual document processing, not
mocks.

Usage:
    python scripts/test_phase1_integration.py [--pdf PATH] [--preset NAME]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from pipeline.core.pipeline_manager import PipelineManager
from pipeline.core.job_store import JobStatus


def run_integration_test(
    pdf_path: str,
    preset: str = "fast",
    timeout_seconds: int = 120,
) -> bool:
    """
    Run a full integration test with the real pipeline.
    
    Returns True if successful, False otherwise.
    """
    print("=" * 60)
    print("Phase 1 Integration Test")
    print("=" * 60)
    
    # Validate input file
    pdf = Path(pdf_path)
    if not pdf.exists():
        print(f"❌ ERROR: PDF not found: {pdf}")
        return False
    
    print(f"📄 Input PDF: {pdf}")
    print(f"⚙️  Preset: {preset}")
    print(f"⏱️  Timeout: {timeout_seconds}s")
    print()
    
    # Setup output directory
    output_dir = project_root / "output" / "phase1_integration_test"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Database path (separate from main db)
    db_path = str(output_dir / "integration_test_jobs.db")
    
    print("🚀 Starting PipelineManager...")
    mgr = PipelineManager(
        pipeline_preset=preset,
        num_workers=1,
        db_path=db_path,
        queue_maxsize=10,
    )
    
    try:
        mgr.start()
        print("✅ PipelineManager started")
        print()
        
        # Submit job
        print("📥 Submitting job...")
        job_output = output_dir / "job_output"
        job_id = mgr.dispatcher.submit(
            input_path=str(pdf),
            output_dir=str(job_output),
            source="integration_test",
        )
        print(f"✅ Job submitted: {job_id}")
        print()
        
        # Poll for completion
        print("⏳ Waiting for job completion...")
        start_time = time.time()
        last_status = None
        
        while True:
            elapsed = time.time() - start_time
            if elapsed > timeout_seconds:
                print(f"❌ TIMEOUT: Job did not complete within {timeout_seconds}s")
                return False
            
            job = mgr.job_store.get_job(job_id)
            if job is None:
                print("❌ ERROR: Job not found in database")
                return False
            
            if job.status != last_status:
                print(f"   Status: {job.status.value} (elapsed: {elapsed:.1f}s)")
                last_status = job.status
            
            # Check terminal states
            if job.status == JobStatus.COMPLETED:
                print()
                print("✅ Job COMPLETED successfully!")
                break
            elif job.status == JobStatus.COMPLETED_PARTIAL:
                print()
                print("⚠️  Job COMPLETED_PARTIAL (doc ok, KIE failed)")
                print(f"   Error: {job.error}")
                break
            elif job.status == JobStatus.FAILED:
                print()
                print(f"❌ Job FAILED: {job.error}")
                return False
            elif job.status == JobStatus.TIMED_OUT:
                print()
                print("❌ Job TIMED_OUT by health monitor")
                return False
            
            time.sleep(2.0)
        
        # Verify outputs
        print()
        print("🔍 Verifying outputs...")
        
        markdown_path = job_output / "document.md"
        if markdown_path.exists():
            size = markdown_path.stat().st_size
            print(f"   ✅ document.md exists ({size} bytes)")
        else:
            print("   ❌ document.md NOT found")
            return False
        
        key_info_path = job_output / "key_info.json"
        if key_info_path.exists():
            size = key_info_path.stat().st_size
            print(f"   ✅ key_info.json exists ({size} bytes)")
        else:
            print(f"   ⚠️  key_info.json NOT found (KIE may have failed or been skipped)")
        
        # Report job details
        print()
        print("📊 Job Details:")
        print(f"   Input: {job.input_path}")
        print(f"   Output: {job.output_dir}")
        print(f"   Status: {job.status.value}")
        print(f"   Duration: {job.duration_seconds:.2f}s" if job.duration_seconds else "   Duration: N/A")
        
        print()
        print("=" * 60)
        print("✅ PHASE 1 INTEGRATION TEST PASSED")
        print("=" * 60)
        return True
        
    except Exception as exc:
        print()
        print(f"❌ EXCEPTION: {exc}")
        import traceback
        traceback.print_exc()
        return False
        
    finally:
        print()
        print("🛑 Stopping PipelineManager...")
        mgr.stop()
        print("✅ PipelineManager stopped")


def main():
    parser = argparse.ArgumentParser(description="Phase 1 Integration Test")
    parser.add_argument(
        "--pdf",
        default="input/document.pdf",
        help="Path to test PDF file (default: input/document.pdf)",
    )
    parser.add_argument(
        "--preset",
        default="fast",
        help="Pipeline preset to use (default: fast)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Timeout in seconds (default: 120)",
    )
    
    args = parser.parse_args()
    
    success = run_integration_test(
        pdf_path=args.pdf,
        preset=args.preset,
        timeout_seconds=args.timeout,
    )
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
