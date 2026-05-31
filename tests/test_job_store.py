"""
Unit tests for pipeline.core.job_store module.

Tests cover:
  - Database initialization and schema creation
  - WAL mode verification
  - Crash recovery (INTERRUPTED marking on startup)
  - Full Job CRUD lifecycle
  - Queue position calculation
  - Aggregate statistics
  - Stale job detection
  - KIE template CRUD
  - Concurrent read safety
"""

import pytest
import sqlite3
import time
import threading
from pathlib import Path
from pipeline.core.job_store import JobStore, JobStatus, Job


@pytest.fixture
def db_path(tmp_path):
    """Provide a temporary database path for each test."""
    return str(tmp_path / "test_jobs.db")


@pytest.fixture
def store(db_path):
    """Provide a fresh JobStore instance for each test."""
    return JobStore(db_path=db_path)


# ─── Schema & Initialization ────────────────────────────────────────

class TestInitialization:

    def test_creates_database_file(self, db_path):
        """Database file is created on initialization."""
        store = JobStore(db_path=db_path)
        assert Path(db_path).exists()

    def test_creates_parent_directories(self, tmp_path):
        """Parent directories are created if they don't exist."""
        deep_path = str(tmp_path / "a" / "b" / "c" / "test.db")
        store = JobStore(db_path=deep_path)
        assert Path(deep_path).exists()

    def test_wal_mode_enabled(self, db_path):
        """WAL journal mode is active for concurrent read support."""
        store = JobStore(db_path=db_path)
        conn = sqlite3.connect(db_path)
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        conn.close()
        assert mode.lower() == "wal"

    def test_jobs_table_exists(self, db_path):
        """The jobs table is created with expected columns."""
        store = JobStore(db_path=db_path)
        conn = sqlite3.connect(db_path)
        cols = conn.execute("PRAGMA table_info(jobs)").fetchall()
        col_names = {c[1] for c in cols}
        conn.close()
        expected = {
            "id", "input_path", "output_dir", "status", "source",
            "created_at", "started_at", "completed_at", "duration_seconds",
            "error", "kie_config", "webhook_url", "metadata", "result_summary",
        }
        assert expected.issubset(col_names)

    def test_kie_templates_table_exists(self, db_path):
        """The kie_templates table is created."""
        store = JobStore(db_path=db_path)
        conn = sqlite3.connect(db_path)
        cols = conn.execute("PRAGMA table_info(kie_templates)").fetchall()
        col_names = {c[1] for c in cols}
        conn.close()
        assert "name" in col_names
        assert "system_prompt" in col_names


# ─── Crash Recovery ─────────────────────────────────────────────────

class TestCrashRecovery:

    def test_processing_jobs_marked_interrupted_on_startup(self, db_path):
        """PROCESSING jobs from a previous session become INTERRUPTED."""
        # First session: create a job and set it to PROCESSING
        store1 = JobStore(db_path=db_path)
        job_id = store1.create_job("/in/a.pdf", "/out/a", source="api")
        store1.update_status(job_id, JobStatus.PROCESSING)

        # Simulate crash: create a new JobStore (triggers _init_db crash recovery)
        store2 = JobStore(db_path=db_path)
        job = store2.get_job(job_id)
        assert job.status == JobStatus.INTERRUPTED
        assert "restarted" in job.error.lower()

    def test_kie_running_jobs_marked_interrupted_on_startup(self, db_path):
        """KIE_RUNNING jobs from a previous session become INTERRUPTED."""
        store1 = JobStore(db_path=db_path)
        job_id = store1.create_job("/in/a.pdf", "/out/a")
        store1.update_status(job_id, JobStatus.PROCESSING)
        store1.update_status(job_id, JobStatus.KIE_RUNNING)

        store2 = JobStore(db_path=db_path)
        job = store2.get_job(job_id)
        assert job.status == JobStatus.INTERRUPTED

    def test_completed_jobs_not_affected_by_crash_recovery(self, db_path):
        """COMPLETED jobs are not touched on restart."""
        store1 = JobStore(db_path=db_path)
        job_id = store1.create_job("/in/a.pdf", "/out/a")
        store1.update_status(job_id, JobStatus.PROCESSING)
        store1.update_status(job_id, JobStatus.COMPLETED)

        store2 = JobStore(db_path=db_path)
        job = store2.get_job(job_id)
        assert job.status == JobStatus.COMPLETED

    def test_pending_jobs_survive_crash_recovery(self, db_path):
        """PENDING jobs are NOT affected by crash recovery (they stay PENDING)."""
        store1 = JobStore(db_path=db_path)
        job_id = store1.create_job("/in/a.pdf", "/out/a")

        store2 = JobStore(db_path=db_path)
        job = store2.get_job(job_id)
        assert job.status == JobStatus.PENDING


# ─── Get Pending Jobs ───────────────────────────────────────────────

class TestGetPendingJobs:

    def test_returns_empty_when_no_pending(self, store):
        """No PENDING jobs → empty list."""
        assert store.get_pending_jobs() == []

    def test_returns_pending_jobs_oldest_first(self, store):
        """PENDING jobs are returned in creation order."""
        id1 = store.create_job("/in/1.pdf", "/out/1")
        id2 = store.create_job("/in/2.pdf", "/out/2")
        id3 = store.create_job("/in/3.pdf", "/out/3")

        pending = store.get_pending_jobs()
        assert [j.id for j in pending] == [id1, id2, id3]

    def test_excludes_non_pending_jobs(self, store):
        """Only PENDING jobs are returned; other statuses are excluded."""
        id_pending = store.create_job("/in/1.pdf", "/out/1")
        id_processing = store.create_job("/in/2.pdf", "/out/2")
        store.update_status(id_processing, JobStatus.PROCESSING)
        id_completed = store.create_job("/in/3.pdf", "/out/3")
        store.update_status(id_completed, JobStatus.PROCESSING)
        store.update_status(id_completed, JobStatus.COMPLETED)

        pending = store.get_pending_jobs()
        assert len(pending) == 1
        assert pending[0].id == id_pending


# ─── Job CRUD ────────────────────────────────────────────────────────

class TestCreateJob:

    def test_creates_job_with_pending_status(self, store):
        job_id = store.create_job("/in/doc.pdf", "/out/job1")
        job = store.get_job(job_id)
        assert job.status == JobStatus.PENDING
        assert Path(job.input_path) == Path("/in/doc.pdf").resolve()
        assert Path(job.output_dir) == Path("/out/job1").resolve()

    def test_unique_job_ids(self, store):
        """Each job gets a unique UUID."""
        ids = [store.create_job(f"/in/{i}.pdf", f"/out/{i}") for i in range(10)]
        assert len(set(ids)) == 10

    def test_stores_kie_config_as_json(self, store):
        """kie_config dict is serialized to JSON and back."""
        kie = {"system_prompt": "Extract fields", "extraction_keys": ["name", "date"]}
        job_id = store.create_job("/in/a.pdf", "/out/a", kie_config=kie)
        job = store.get_job(job_id)
        assert job.kie_config == kie

    def test_stores_metadata_as_json(self, store):
        meta = {"client_version": "2.0", "priority": "high"}
        job_id = store.create_job("/in/a.pdf", "/out/a", metadata=meta)
        job = store.get_job(job_id)
        assert job.metadata == meta

    def test_source_defaults_to_api(self, store):
        job_id = store.create_job("/in/a.pdf", "/out/a")
        job = store.get_job(job_id)
        assert job.source == "api"

    def test_custom_source(self, store):
        job_id = store.create_job("/in/a.pdf", "/out/a", source="cli")
        job = store.get_job(job_id)
        assert job.source == "cli"


class TestUpdateStatus:

    def test_sets_started_at_on_processing(self, store):
        job_id = store.create_job("/in/a.pdf", "/out/a")
        store.update_status(job_id, JobStatus.PROCESSING)
        job = store.get_job(job_id)
        assert job.started_at is not None

    def test_computes_duration_on_completion(self, store):
        job_id = store.create_job("/in/a.pdf", "/out/a")
        store.update_status(job_id, JobStatus.PROCESSING)
        time.sleep(0.1)  # Ensure measurable duration
        store.update_status(job_id, JobStatus.COMPLETED)
        job = store.get_job(job_id)
        assert job.duration_seconds is not None
        assert job.duration_seconds >= 0.05

    def test_stores_error_on_failure(self, store):
        job_id = store.create_job("/in/a.pdf", "/out/a")
        store.update_status(job_id, JobStatus.PROCESSING)
        store.update_status(job_id, JobStatus.FAILED, error="Corrupt PDF")
        job = store.get_job(job_id)
        assert job.error == "Corrupt PDF"

    def test_nonexistent_job_is_noop(self, store):
        """Updating a nonexistent job doesn't raise."""
        store.update_status("nonexistent-id", JobStatus.PROCESSING)

    def test_completed_partial_with_error(self, store):
        """COMPLETED_PARTIAL stores the KIE error."""
        job_id = store.create_job("/in/a.pdf", "/out/a")
        store.update_status(job_id, JobStatus.PROCESSING)
        store.update_status(job_id, JobStatus.KIE_RUNNING)
        store.update_status(
            job_id, JobStatus.COMPLETED_PARTIAL,
            error="KIE failed: LLM timeout"
        )
        job = store.get_job(job_id)
        assert job.status == JobStatus.COMPLETED_PARTIAL
        assert "LLM timeout" in job.error


class TestGetJob:

    def test_returns_none_for_nonexistent(self, store):
        assert store.get_job("nonexistent") is None

    def test_returns_job_dataclass(self, store):
        job_id = store.create_job("/in/a.pdf", "/out/a")
        job = store.get_job(job_id)
        assert isinstance(job, Job)
        assert job.id == job_id


# ─── Queue Position ─────────────────────────────────────────────────

class TestQueuePosition:

    def test_returns_position_for_pending_jobs(self, store):
        """PENDING jobs get 1-based positions in creation order."""
        id1 = store.create_job("/in/1.pdf", "/out/1")
        id2 = store.create_job("/in/2.pdf", "/out/2")
        id3 = store.create_job("/in/3.pdf", "/out/3")

        assert store.get_queue_position(id1) == 1
        assert store.get_queue_position(id2) == 2
        assert store.get_queue_position(id3) == 3

    def test_returns_none_for_processing_job(self, store):
        """Non-PENDING jobs have no queue position."""
        job_id = store.create_job("/in/a.pdf", "/out/a")
        store.update_status(job_id, JobStatus.PROCESSING)
        assert store.get_queue_position(job_id) is None

    def test_position_updates_when_earlier_job_completes(self, store):
        id1 = store.create_job("/in/1.pdf", "/out/1")
        id2 = store.create_job("/in/2.pdf", "/out/2")
        assert store.get_queue_position(id2) == 2

        store.update_status(id1, JobStatus.PROCESSING)
        assert store.get_queue_position(id2) == 1  # moved up


# ─── Queue Stats ────────────────────────────────────────────────────

class TestQueueStats:

    def test_empty_database_returns_zero_counts(self, store):
        stats = store.queue_stats()
        assert stats["pending_count"] == 0
        assert stats["completed_count"] == 0

    def test_counts_by_status(self, store):
        store.create_job("/in/1.pdf", "/out/1")
        store.create_job("/in/2.pdf", "/out/2")
        j3 = store.create_job("/in/3.pdf", "/out/3")
        store.update_status(j3, JobStatus.PROCESSING)

        stats = store.queue_stats()
        assert stats["pending_count"] == 2
        assert stats["processing_count"] == 1

    def test_avg_processing_time(self, store):
        for i in range(3):
            jid = store.create_job(f"/in/{i}.pdf", f"/out/{i}")
            store.update_status(jid, JobStatus.PROCESSING)
            store.update_status(jid, JobStatus.COMPLETED)
        stats = store.queue_stats()
        assert stats["avg_processing_time"] is not None


# ─── List Jobs ───────────────────────────────────────────────────────

class TestListJobs:

    def test_returns_all_jobs_newest_first(self, store):
        for i in range(5):
            store.create_job(f"/in/{i}.pdf", f"/out/{i}")
        jobs = store.list_jobs()
        assert len(jobs) == 5
        # Newest first
        assert jobs[0].created_at >= jobs[-1].created_at

    def test_status_filter(self, store):
        j1 = store.create_job("/in/1.pdf", "/out/1")
        j2 = store.create_job("/in/2.pdf", "/out/2")
        store.update_status(j1, JobStatus.PROCESSING)

        pending = store.list_jobs(status=JobStatus.PENDING)
        assert len(pending) == 1
        assert pending[0].id == j2

    def test_pagination(self, store):
        for i in range(10):
            store.create_job(f"/in/{i}.pdf", f"/out/{i}")

        page1 = store.list_jobs(limit=3, offset=0)
        page2 = store.list_jobs(limit=3, offset=3)
        assert len(page1) == 3
        assert len(page2) == 3
        assert page1[0].id != page2[0].id


# ─── Stale Job Detection ────────────────────────────────────────────

class TestStaleJobs:

    def test_no_stale_jobs_initially(self, store):
        assert store.detect_stale_jobs() == []

    def test_detects_stale_processing_job(self, store):
        """A job stuck in PROCESSING longer than threshold is detected."""
        job_id = store.create_job("/in/a.pdf", "/out/a")
        store.update_status(job_id, JobStatus.PROCESSING)

        # With max_age_seconds=0, the job is immediately stale
        stale = store.detect_stale_jobs(max_age_seconds=0)
        assert job_id in stale


# ─── Concurrent Reads ───────────────────────────────────────────────

class TestConcurrency:

    def test_concurrent_reads_dont_block(self, store):
        """Multiple threads can read simultaneously (WAL mode)."""
        job_id = store.create_job("/in/a.pdf", "/out/a")
        results = []
        errors = []

        def reader():
            try:
                job = store.get_job(job_id)
                results.append(job.id)
            except Exception as e:
                errors.append(str(e))

        threads = [threading.Thread(target=reader) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)

        assert len(errors) == 0
        assert len(results) == 10
        assert all(r == job_id for r in results)


# ─── KIE Template CRUD ──────────────────────────────────────────────

class TestKIETemplates:

    def test_create_and_get_template(self, store):
        store.save_kie_template(
            name="invoice_v1",
            description="Invoice extraction template",
            system_prompt="Extract invoice fields...",
            extraction_keys=["invoice_no", "total", "date"],
            regex_patterns={"invoice_no": r"INV-\d+"},
        )
        tmpl = store.get_kie_template("invoice_v1")
        assert tmpl is not None
        assert tmpl["name"] == "invoice_v1"
        assert tmpl["extraction_keys"] == ["invoice_no", "total", "date"]
        assert tmpl["regex_patterns"] == {"invoice_no": r"INV-\d+"}

    def test_update_existing_template(self, store):
        """Saving with same name updates the template."""
        store.save_kie_template(name="t1", extraction_keys=["a"])
        store.save_kie_template(name="t1", extraction_keys=["a", "b"])
        tmpl = store.get_kie_template("t1")
        assert tmpl["extraction_keys"] == ["a", "b"]

    def test_update_preserves_created_at(self, store):
        store.save_kie_template(name="t1", extraction_keys=["a"])
        t1 = store.get_kie_template("t1")
        original_created = t1["created_at"]

        time.sleep(0.05)
        store.save_kie_template(name="t1", extraction_keys=["a", "b"])
        t1_updated = store.get_kie_template("t1")
        assert t1_updated["created_at"] == original_created
        assert t1_updated["updated_at"] > original_created

    def test_get_nonexistent_template(self, store):
        assert store.get_kie_template("nonexistent") is None

    def test_list_templates(self, store):
        store.save_kie_template(name="alpha")
        store.save_kie_template(name="beta")
        store.save_kie_template(name="gamma")
        templates = store.list_kie_templates()
        names = [t["name"] for t in templates]
        assert names == ["alpha", "beta", "gamma"]  # ordered by name

    def test_delete_template(self, store):
        store.save_kie_template(name="to_delete")
        assert store.delete_kie_template("to_delete") is True
        assert store.get_kie_template("to_delete") is None

    def test_delete_nonexistent_returns_false(self, store):
        assert store.delete_kie_template("ghost") is False
