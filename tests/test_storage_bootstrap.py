from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from pipeline.core.job_store import JobStore
from pipeline.storage.bootstrap import SCHEMA_VERSION


def test_fresh_bootstrap_writes_schema_version(tmp_path):
    db_path = tmp_path / "fresh.db"
    artifacts_root = tmp_path / "artifacts"

    store = JobStore(db_path=str(db_path), artifacts_root=str(artifacts_root))

    assert Path(store.db_path).exists()
    with sqlite3.connect(store.db_path) as conn:
        row = conn.execute(
            "SELECT value FROM schema_meta WHERE key = 'schema_version'"
        ).fetchone()

    assert row is not None
    assert row[0] == SCHEMA_VERSION


def test_legacy_database_without_schema_meta_fails_fast(tmp_path):
    db_path = tmp_path / "legacy.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE jobs (id TEXT PRIMARY KEY)")
        conn.commit()

    with pytest.raises(RuntimeError, match="Legacy database detected"):
        JobStore(
            db_path=str(db_path),
            artifacts_root=str(tmp_path / "artifacts"),
        )
