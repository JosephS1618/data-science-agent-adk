"""Centralized runtime configuration helpers for the analysis agent."""

from __future__ import annotations

import os
from pathlib import Path

MAX_SQL_ROWS = 500


def get_sandbox_dir() -> Path:
    """Return the resolved sandbox directory path, creating it if needed."""
    sandbox = Path(os.getenv("SANDBOX_DIR", "./_sandbox")).expanduser().resolve()
    sandbox.mkdir(parents=True, exist_ok=True)
    return sandbox


def get_db_path() -> Path:
    """Return the resolved DuckDB warehouse path, ensuring its parent dir exists."""
    db_path = Path(os.getenv("DATA_DB_PATH", "./data/warehouse.duckdb")).expanduser().resolve()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return db_path


def get_database_url() -> str | None:
    """Return optional PostgreSQL SQLAlchemy URL from DATABASE_URL, or None if unset."""
    raw = os.getenv("DATABASE_URL", "").strip()
    return raw or None
