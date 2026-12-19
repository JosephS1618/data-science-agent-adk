from pathlib import Path

import duckdb

from app.analysis_agent.config import get_db_path, get_sandbox_dir
from scripts.seed_db import seed_all


def test_config_honors_env_vars(monkeypatch, tmp_path: Path):
    sandbox = tmp_path / "custom_sandbox"
    db_file = tmp_path / "nested" / "custom.duckdb"
    monkeypatch.setenv("SANDBOX_DIR", str(sandbox))
    monkeypatch.setenv("DATA_DB_PATH", str(db_file))

    resolved_sandbox = get_sandbox_dir()
    resolved_db = get_db_path()

    assert resolved_sandbox == sandbox.resolve()
    assert resolved_sandbox.is_dir()
    assert resolved_db == db_file.resolve()
    assert resolved_db.parent.is_dir()


def test_no_hardcoded_personal_paths_in_app():
    app_dir = Path("app")
    offenders = []
    for py_file in app_dir.rglob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        if "/Users/" in content:
            offenders.append(str(py_file))
    assert offenders == [], f"Found hardcoded /Users/ paths in: {offenders}"


def test_seed_all_creates_duckdb_tables_and_csvs(tmp_path: Path):
    db_path = tmp_path / "warehouse.duckdb"
    sandbox_dir = tmp_path / "sandbox"

    summary = seed_all(db_path=db_path, sandbox_dir=sandbox_dir)

    assert db_path.exists()
    assert (sandbox_dir / "sample.csv").exists()
    assert (sandbox_dir / "customers-1000.csv").exists()

    expected_tables = {
        "customers",
        "products",
        "orders",
        "order_items",
        "marketing_spend",
        "legacy_leads_2020",
    }
    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        actual_tables = {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
        assert expected_tables.issubset(actual_tables)
        for table in expected_tables:
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            assert count > 0
            assert count == summary["table_rows"][table]
    finally:
        conn.close()
