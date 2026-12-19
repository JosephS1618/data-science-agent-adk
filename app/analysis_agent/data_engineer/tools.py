"""Data engineering tools backed by the live warehouse connector and SQL guardrails."""

import os

import pandas as pd

from app.config import get_sandbox_dir
from app.db import get_connector
from app.guardrails import validate_sql


def list_tables() -> dict:
    """Lists all tables in the connected warehouse with row counts and column counts.

    Returns:
        Dictionary with status and a list of table summaries.
    """
    try:
        tables = get_connector().list_tables()
        return {"status": "success", "tables": tables}
    except Exception as e:  # noqa: BLE001 - return structured error to the LLM
        return {"error": str(e)}


def describe_table(table_name: str) -> dict:
    """Returns schema metadata (column names, types, nullability) and 3 sample rows for a table.

    Args:
        table_name: Name of the warehouse table to inspect.

    Returns:
        Dictionary with table_name, row_count, columns, and sample_rows.
    """
    try:
        return get_connector().describe_table(table_name)
    except Exception as e:  # noqa: BLE001 - return structured error to the LLM
        return {"error": str(e)}


def profile_column(table_name: str, column_name: str) -> dict:
    """Profiles null rate, distinct count, and summary statistics for one warehouse column.

    Args:
        table_name: Name of the warehouse table.
        column_name: Name of the column to profile.

    Returns:
        Dictionary with dtype, null_count, null_pct, distinct_count, and type-specific stats.
    """
    try:
        return get_connector().profile_column(table_name, column_name)
    except Exception as e:  # noqa: BLE001 - return structured error to the LLM
        return {"error": str(e)}


def clean_datasets(
    transaction_filename: str = "sample.csv",
    customer_filename: str = "customers-1000.csv",
) -> dict:
    """Cleans and normalizes legacy transaction and customer CSVs into Parquet files in the sandbox.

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
    """Executes a validated read-only SQL query against the live data warehouse.

    All queries are AST-validated by sqlglot (read-only SELECT/WITH only, no external I/O,
    live schema check, and temporal join governance). Results are capped at 500 rows.

    Args:
        query: A read-only SELECT or WITH SQL statement.

    Returns:
        Dictionary with results, columns, row_count, returned_rows, and truncated flag.
    """
    try:
        connector = get_connector()
        schema_map = connector.get_schema_map()
        validation = validate_sql(query, schema_map=schema_map)
        if not validation.allowed:
            return {
                "status": "blocked_by_guardrail",
                "error": validation.reason,
                "tables_referenced": validation.tables_referenced,
            }
        return connector.execute_readonly_sql(query)
    except Exception as e:  # noqa: BLE001 - return structured error to the LLM
        return {"error": str(e)}


def materialize_query_to_parquet(query: str, output_name: str) -> dict:
    """Executes a validated read-only SQL query and saves the full result as a sandbox Parquet file.

    Use this to prepare joined, filtered, or aggregated feature tables for `stats_agent` modeling
    without truncating at the 500-row LLM preview limit.

    Args:
        query: A read-only SELECT or WITH SQL statement.
        output_name: Target filename (e.g. 'daily_revenue_marketing.parquet').

    Returns:
        Dictionary with status, filename, filepath, row_count, and columns.
    """
    try:
        connector = get_connector()
        schema_map = connector.get_schema_map()
        validation = validate_sql(query, schema_map=schema_map)
        if not validation.allowed:
            return {
                "status": "blocked_by_guardrail",
                "error": validation.reason,
                "tables_referenced": validation.tables_referenced,
            }
        return connector.export_query_to_parquet(query, output_name)
    except Exception as e:  # noqa: BLE001 - return structured error to the LLM
        return {"error": str(e)}


def ingest_csv_to_table(csv_filename: str, table_name: str) -> dict:
    """Loads a CSV from the sandbox into a new table in the local DuckDB warehouse.

    Protected core warehouse tables cannot be overwritten.

    Args:
        csv_filename: Name of the CSV file inside the sandbox directory.
        table_name: Desired alphanumeric/underscore table name.

    Returns:
        Dictionary with status, table_name, row_count, and columns.
    """
    try:
        return get_connector().ingest_csv_to_table(csv_filename, table_name)
    except Exception as e:  # noqa: BLE001 - return structured error to the LLM
        return {"status": "error", "error": str(e)}
