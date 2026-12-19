from pathlib import Path

import pytest

from app.analysis_agent.data_engineer import tools as de_tools
from app.analysis_agent.stats_agent import tools as st_tools
from scripts.seed_db import seed_all


@pytest.fixture
def seeded_env(monkeypatch, tmp_path: Path) -> tuple[Path, Path]:
    db_path = tmp_path / "warehouse.duckdb"
    sandbox_dir = tmp_path / "sandbox"
    seed_all(db_path=db_path, sandbox_dir=sandbox_dir)
    monkeypatch.setenv("DATA_DB_PATH", str(db_path))
    monkeypatch.setenv("SANDBOX_DIR", str(sandbox_dir))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    return db_path, sandbox_dir


def test_list_and_describe_tables(seeded_env):
    listing = de_tools.list_tables()
    assert listing["status"] == "success"
    names = {t["table_name"] for t in listing["tables"]}
    assert {
        "customers",
        "products",
        "orders",
        "order_items",
        "marketing_spend",
        "legacy_leads_2020",
    }.issubset(names)

    desc = de_tools.describe_table("orders")
    assert desc["table_name"] == "orders"
    assert desc["row_count"] > 1000
    assert len(desc["sample_rows"]) == 3
    col_names = {c["name"] for c in desc["columns"]}
    assert {"order_id", "customer_id", "order_date", "revenue"}.issubset(col_names)

    missing = de_tools.describe_table("nonexistent_table")
    assert "error" in missing


def test_profile_column_numeric_datetime_categorical(seeded_env):
    num = de_tools.profile_column("orders", "revenue")
    assert "error" not in num
    assert "mean" in num
    assert "median" in num
    assert num["null_count"] == 0

    dt = de_tools.profile_column("orders", "order_date")
    assert "error" not in dt
    assert "min_date" in dt
    assert "max_date" in dt

    cat = de_tools.profile_column("orders", "channel")
    assert "error" not in cat
    assert len(cat["top_values"]) > 0

    bad = de_tools.profile_column("orders", "does_not_exist")
    assert "error" in bad


def test_materialize_query_to_parquet_and_run_regression(seeded_env):
    query = """
        WITH daily_orders AS (
            SELECT CAST(order_date AS DATE) AS dt, SUM(revenue) AS daily_revenue
            FROM orders
            GROUP BY 1
        )
        SELECT d.dt, d.daily_revenue, m.paid_search_spend, m.social_spend
        FROM daily_orders d
        JOIN marketing_spend m ON d.dt = CAST(m.date AS DATE)
        ORDER BY d.dt
    """
    mat = de_tools.materialize_query_to_parquet(query, "daily_rev_mkt")
    assert mat["status"] == "success"
    assert mat["filename"] == "daily_rev_mkt.parquet"
    assert mat["row_count"] == 365
    assert Path(mat["filepath"]).exists()

    reg = st_tools.run_linear_regression(
        mat["filename"],
        ["paid_search_spend", "social_spend"],
        "daily_revenue",
    )
    assert "error" not in reg
    assert reg["n_observations"] == 365
    assert reg["r_squared"] > 0.05


def test_stats_load_parquet_reads_warehouse_table_directly(seeded_env):
    df = st_tools.load_parquet("orders")
    assert len(df) > 1000
    assert "revenue" in df.columns

    # Direct stats tool invocation using warehouse table name
    res = st_tools.predict_probability("customers", "churned")
    assert "error" not in res
    assert res["task_type"] == "binary"
    assert res["roc_auc"] > 0.7


def test_ingest_csv_to_table_and_protections(seeded_env):
    _, sandbox_dir = seeded_env
    new_csv = sandbox_dir / "campaigns.csv"
    new_csv.write_text(
        "campaign_id,launch_date,budget\nCMP-1,2025-05-01,1200\nCMP-2,2025-06-15,2500\n",
        encoding="utf-8",
    )

    ok = de_tools.ingest_csv_to_table("campaigns.csv", "marketing_campaigns")
    assert ok["status"] == "success"
    assert ok["row_count"] == 2

    check = de_tools.execute_sql_query("SELECT COUNT(*) AS n FROM marketing_campaigns")
    assert "error" not in check
    assert check["results"][0]["n"] == 2

    # Protected core warehouse table cannot be overwritten
    protected = de_tools.ingest_csv_to_table("campaigns.csv", "orders")
    assert protected["status"] == "error"
    assert "protected" in protected["error"].lower()

    # Invalid identifier rejected
    invalid = de_tools.ingest_csv_to_table("campaigns.csv", "bad-table;drop")
    assert invalid["status"] == "error"
