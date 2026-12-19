from pathlib import Path

import pandas as pd
import pytest

from app.analysis_agent.data_engineer.tools import clean_datasets, execute_sql_query
from app.config import MAX_SQL_ROWS
from scripts.seed_db import seed_all


@pytest.fixture
def seeded_sandbox(monkeypatch, tmp_path: Path) -> Path:
    sandbox_dir = tmp_path / "sandbox"
    db_path = tmp_path / "warehouse.duckdb"
    seed_all(db_path=db_path, sandbox_dir=sandbox_dir)
    monkeypatch.setenv("SANDBOX_DIR", str(sandbox_dir))
    monkeypatch.setenv("DATA_DB_PATH", str(db_path))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    return sandbox_dir


def test_clean_datasets_success_and_preserves_datetime(seeded_sandbox: Path):
    result = clean_datasets()
    assert result["status"] == "success"
    assert result["transactions_rows"] == 365
    assert result["customers_rows"] == 1000
    assert Path(result["transactions_path"]).exists()
    assert Path(result["customers_path"]).exists()

    df_cust = pd.read_parquet(result["customers_path"])
    assert pd.api.types.is_datetime64_any_dtype(df_cust["Subscription Date"])

    df_trans = pd.read_parquet(result["transactions_path"])
    assert pd.api.types.is_datetime64_any_dtype(df_trans["date"])


def test_clean_datasets_missing_files_returns_error(monkeypatch, tmp_path: Path):
    empty_sandbox = tmp_path / "empty"
    empty_sandbox.mkdir()
    monkeypatch.setenv("SANDBOX_DIR", str(empty_sandbox))

    result = clean_datasets()
    assert result["status"] == "error"
    assert "seed_db.py" in result["error"]


def test_execute_sql_query_valid_and_truncation(seeded_sandbox: Path):
    agg = execute_sql_query("SELECT COUNT(*) AS n FROM orders")
    assert "error" not in agg
    assert agg["results"][0]["n"] > 1000
    assert agg["truncated"] is False

    # customers has 1000 rows, exceeding MAX_SQL_ROWS (500)
    full = execute_sql_query("SELECT * FROM customers")
    assert "error" not in full
    assert full["row_count"] == 1000
    assert full["returned_rows"] == MAX_SQL_ROWS
    assert full["truncated"] is True


@pytest.mark.parametrize(
    "bad_query",
    [
        "DROP TABLE orders",
        "DELETE FROM customers WHERE 1=1",
        "INSERT INTO orders (order_id) VALUES ('x')",
        "COPY customers TO '/tmp/leak.csv'",
        "CREATE TABLE evil AS SELECT 1",
    ],
)
def test_execute_sql_query_rejects_ddl_dml(seeded_sandbox: Path, bad_query: str):
    result = execute_sql_query(bad_query)
    assert result.get("status") == "blocked_by_guardrail"
    assert "error" in result


def test_execute_sql_query_blocks_external_file_and_temporal_join(seeded_sandbox: Path):
    secret = seeded_sandbox / "secret.csv"
    secret.write_text("col\nsecret_value\n", encoding="utf-8")

    ext_res = execute_sql_query(f"SELECT * FROM read_csv('{secret}')")
    assert ext_res.get("status") == "blocked_by_guardrail"

    join_res = execute_sql_query(
        "SELECT * FROM orders o JOIN legacy_leads_2020 l ON o.order_id = l.lead_id"
    )
    assert join_res.get("status") == "blocked_by_guardrail"
    assert "temporal governance" in join_res["error"].lower()
