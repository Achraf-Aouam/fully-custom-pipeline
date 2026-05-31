"""
Verify that Phase 0 dependencies are installed and functional.
"""

import pytest


def test_httpx_import_and_async():
    """httpx is importable and supports async."""
    import httpx
    assert hasattr(httpx, "AsyncClient")
    assert hasattr(httpx, "Client")
    # Verify minimum version
    from packaging.version import Version
    assert Version(httpx.__version__) >= Version("0.27.0")


def test_click_import_and_basics():
    """click is importable and supports command groups."""
    import click
    assert hasattr(click, "group")
    assert hasattr(click, "command")
    assert hasattr(click, "option")


def test_sqlite3_available():
    """sqlite3 is available in the standard library (no install needed)."""
    import sqlite3
    # Verify WAL mode support
    import tempfile, os
    db_path = os.path.join(tempfile.mkdtemp(), "test.db")
    conn = sqlite3.connect(db_path)
    mode = conn.execute("PRAGMA journal_mode=WAL").fetchone()[0]
    conn.close()
    os.unlink(db_path)
    assert mode.lower() == "wal"
