import os
import re

import duckdb
import pandas as pd

from ..config import MAX_SQL_ROWS, get_sandbox_dir

_FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(DROP|DELETE|INSERT|UPDATE|ALTER|CREATE|ATTACH|DETACH|COPY|EXPORT|PRAGMA|CALL)\b",
    re.IGNORECASE,
)


def _strip_sql_comments(sql: str) -> str:
    """Remove single-line and block SQL comments prior to keyword validation."""
    without_block = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", " ", without_block)


def clean_datasets(
    transaction_filename: str = "sample.csv",
    customer_filename: str = "customers-1000.csv",
) -> dict:
    """Cleans and normalizes transaction and customer CSVs into Parquet files in the sandbox.

    Args:
        transaction_filename: Name of the transaction CSV file inside the sandbox directory.
        customer_filename: Name of the customer CSV file inside the sandbox directory.

    Returns:
        Dictionary containing status, Parquet paths, row counts, and column schemas.
    """
    sandbox_dir = get_sandbox_dir()
    safe_trans_name = os.path.basename(transaction_filename)
    safe_cust_name = os.path.basename(customer_filename)

    trans_path = sandbox_dir / safe_trans_name
    cust_path = sandbox_dir / safe_cust_name

    missing = [str(p.name) for p in (trans_path, cust_path) if not p.exists()]
    if missing:
        return {
            "status": "error",
            "error": (
                f"Missing raw CSV file(s) in sandbox ({sandbox_dir}): {', '.join(missing)}. "
                "Run `uv run python scripts/seed_db.py` to generate sample datasets."
            ),
        }

    # Clean transactions
    df_trans = pd.read_csv(trans_path)
    if "date" in df_trans.columns:
        df_trans["date"] = pd.to_datetime(df_trans["date"], errors="coerce")
        df_trans = df_trans.dropna(subset=["date"])
    trans_num_cols = df_trans.select_dtypes(include=["number"]).columns
    df_trans[trans_num_cols] = df_trans[trans_num_cols].fillna(0)
    trans_str_cols = df_trans.select_dtypes(include=["object", "string"]).columns
    df_trans[trans_str_cols] = df_trans[trans_str_cols].fillna("Unknown")

    clean_trans_path = sandbox_dir / "clean_sample.parquet"
    df_trans.to_parquet(clean_trans_path, index=False)

    # Clean customers (fill by dtype so datetime columns stay datetime64)
    df_cust = pd.read_csv(cust_path)
    if "Subscription Date" in df_cust.columns:
        df_cust["Subscription Date"] = pd.to_datetime(
            df_cust["Subscription Date"], errors="coerce"
        )
    cust_num_cols = df_cust.select_dtypes(include=["number"]).columns
    df_cust[cust_num_cols] = df_cust[cust_num_cols].fillna(0)
    cust_str_cols = df_cust.select_dtypes(include=["object", "string"]).columns
    df_cust[cust_str_cols] = df_cust[cust_str_cols].fillna("Unknown")

    clean_cust_path = sandbox_dir / "clean_customers.parquet"
    df_cust.to_parquet(clean_cust_path, index=False)

    return {
        "status": "success",
        "transactions_path": str(clean_trans_path),
        "customers_path": str(clean_cust_path),
        "transactions_rows": len(df_trans),
        "customers_rows": len(df_cust),
        "transactions_columns": df_trans.columns.tolist(),
        "customers_columns": df_cust.columns.tolist(),
    }


def execute_sql_query(query: str) -> dict:
    """Executes a read-only SQL query against the cleaned Parquet tables in DuckDB.

    Two tables are available: `transactions` and `customers`.
    Results are capped at 500 rows for safe model context usage.

    Args:
        query: A read-only SELECT or WITH SQL statement.

    Returns:
        Dictionary with query results, row_count, returned_rows, and truncation flag.
    """
    if not query or not query.strip():
        return {"error": "SQL query must not be empty."}

    stripped = _strip_sql_comments(query).strip()
    match = _FORBIDDEN_SQL_PATTERN.search(stripped)
    if match:
        return {
            "error": (
                f"Rejected unsafe SQL statement containing forbidden keyword '{match.group(1)}'. "
                "Only read-only SELECT/WITH queries are allowed."
            )
        }

    if not re.match(r"^(SELECT|WITH)\b", stripped, re.IGNORECASE):
        return {"error": "Only read-only SELECT or WITH queries are permitted."}

    sandbox_dir = get_sandbox_dir()
    trans_path = sandbox_dir / "clean_sample.parquet"
    cust_path = sandbox_dir / "clean_customers.parquet"

    if not trans_path.exists() and not cust_path.exists():
        return {
            "error": (
                f"No cleaned Parquet files found in {sandbox_dir}. "
                "Run `clean_datasets` first."
            )
        }

    conn = duckdb.connect(database=":memory:")
    try:
        # Materialize temp tables before disabling external access so queries stay sandboxed.
        if trans_path.exists():
            conn.execute(
                "CREATE TEMP TABLE transactions AS SELECT * FROM read_parquet(?)",
                [str(trans_path)],
            )
        if cust_path.exists():
            conn.execute(
                "CREATE TEMP TABLE customers AS SELECT * FROM read_parquet(?)",
                [str(cust_path)],
            )

        conn.execute("SET enable_external_access = false")

        result = conn.execute(query).fetchdf()
        total_rows = len(result)
        truncated = total_rows > MAX_SQL_ROWS
        preview = result.head(MAX_SQL_ROWS).copy()

        for col in preview.select_dtypes(include=["datetime", "datetimetz"]).columns:
            preview[col] = preview[col].astype(str).replace("NaT", None)
        preview = preview.where(pd.notnull(preview), None)

        records = preview.to_dict(orient="records")
        return {
            "results": records,
            "row_count": total_rows,
            "returned_rows": len(records),
            "truncated": truncated,
        }
    except Exception as e:  # noqa: BLE001 - return structured error to the LLM instead of crashing
        return {"error": str(e)}
    finally:
        conn.close()
