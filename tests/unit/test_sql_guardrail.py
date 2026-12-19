from types import SimpleNamespace

import pytest

from app.guardrails.callbacks import sql_guardrail_callback
from app.guardrails.sql_guard import validate_sql

SCHEMA_MAP = {
    "orders": {"order_id", "customer_id", "order_date", "revenue", "status"},
    "customers": {"customer_id", "segment", "country", "churned"},
    "order_items": {"order_item_id", "order_id", "product_id", "quantity", "line_total"},
    "products": {"product_id", "category", "unit_price"},
    "marketing_spend": {"date", "total_spend", "clicks"},
    "legacy_leads_2020": {"lead_id", "created_date", "company", "country", "converted"},
}


@pytest.mark.parametrize(
    "query",
    [
        "SELECT COUNT(*) FROM orders",
        (
            "WITH daily AS (SELECT order_date, SUM(revenue) AS rev FROM orders GROUP BY 1) "
            "SELECT * FROM daily ORDER BY order_date"
        ),
        (
            "SELECT o.order_id, c.segment, p.category, oi.line_total "
            "FROM orders o "
            "JOIN customers c ON o.customer_id = c.customer_id "
            "JOIN order_items oi ON o.order_id = oi.order_id "
            "JOIN products p ON oi.product_id = p.product_id"
        ),
        "SELECT country FROM customers UNION SELECT country FROM customers",
        "SELECT lead_id, converted FROM legacy_leads_2020 WHERE converted = 1",
    ],
)
def test_validate_sql_allows_valid_queries(query: str):
    res = validate_sql(query, schema_map=SCHEMA_MAP)
    assert res.allowed is True, f"Expected allowed for {query!r}, got reason={res.reason}"
    assert res.reason is None
    assert res.normalized_sql is not None


@pytest.mark.parametrize(
    "query,expected_fragment",
    [
        ("", "empty"),
        ("SELECT 1; DROP TABLE orders", "multi-statement"),
        ("DROP TABLE orders", "forbidden"),
        ("DELETE FROM orders WHERE order_id = 'ORD-1'", "forbidden"),
        ("INSERT INTO orders (order_id) VALUES ('x')", "forbidden"),
        ("UPDATE orders SET revenue = 0", "forbidden"),
        ("CREATE TABLE evil AS SELECT 1", "forbidden"),
        ("ALTER TABLE orders ADD COLUMN x INT", "forbidden"),
        ("COPY orders TO '/tmp/out.csv'", "forbidden"),
        ("ATTACH '/tmp/other.db' AS other", "forbidden"),
        ("PRAGMA version", "forbidden"),
        ("SELECT * FROM read_csv('/etc/passwd')", "read_csv"),
        ("SELECT * FROM read_parquet('/tmp/data.parquet')", "read_parquet"),
        ("SELECT * FROM glob('/tmp/*')", "glob"),
        ("SELECT http_get('https://example.com')", "http_get"),
        ("SELECT FROM WHERE", "syntax"),
        ("SELECT * FROM nonexistent_table", "unknown table"),
        ("SELECT o.nonexistent_col FROM orders o", "unknown column"),
        (
            "SELECT * FROM orders o JOIN legacy_leads_2020 l ON o.order_id = l.lead_id",
            "temporal governance",
        ),
        (
            "SELECT country FROM legacy_leads_2020 UNION SELECT country FROM customers",
            "temporal governance",
        ),
        (
            "SELECT * FROM orders, legacy_leads_2020 WHERE orders.order_date = legacy_leads_2020.created_date",
            "temporal governance",
        ),
    ],
)
def test_validate_sql_blocks_unsafe_or_invalid_queries(query: str, expected_fragment: str):
    res = validate_sql(query, schema_map=SCHEMA_MAP)
    assert res.allowed is False, f"Expected blocked for {query!r}"
    assert res.reason is not None
    assert expected_fragment in res.reason.lower()


def test_sql_guardrail_callback_audits_and_blocks(monkeypatch, tmp_path):
    from scripts.seed_db import seed_all

    db_path = tmp_path / "warehouse.duckdb"
    sandbox_dir = tmp_path / "sandbox"
    seed_all(db_path=db_path, sandbox_dir=sandbox_dir)
    monkeypatch.setenv("DATA_DB_PATH", str(db_path))
    monkeypatch.setenv("SANDBOX_DIR", str(sandbox_dir))
    monkeypatch.delenv("DATABASE_URL", raising=False)

    ctx = SimpleNamespace(state={})
    sql_tool = SimpleNamespace(name="execute_sql_query")

    # Allowed query returns None and records audit entry
    allowed_res = sql_guardrail_callback(sql_tool, {"query": "SELECT COUNT(*) FROM orders"}, ctx)
    assert allowed_res is None
    assert len(ctx.state["guardrail_events"]) == 1
    assert ctx.state["guardrail_events"][0]["allowed"] is True

    # Blocked temporal join returns structured blocked dict and records reason
    blocked_res = sql_guardrail_callback(
        sql_tool,
        {"query": "SELECT * FROM orders JOIN legacy_leads_2020 ON orders.order_id = legacy_leads_2020.lead_id"},
        ctx,
    )
    assert blocked_res is not None
    assert blocked_res["status"] == "blocked_by_guardrail"
    assert len(ctx.state["guardrail_events"]) == 2
    assert ctx.state["guardrail_events"][1]["allowed"] is False

    # Non-SQL tools pass through untouched
    other_tool = SimpleNamespace(name="list_tables")
    assert sql_guardrail_callback(other_tool, {}, ctx) is None
    assert len(ctx.state["guardrail_events"]) == 2
