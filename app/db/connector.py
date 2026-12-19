"""Database connector abstraction supporting embedded DuckDB and optional PostgreSQL."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Protocol

import duckdb
import numpy as np
import pandas as pd

from app.config import MAX_SQL_ROWS, get_database_url, get_db_path, get_sandbox_dir

CORE_PROTECTED_TABLES = frozenset(
    {
        "customers",
        "products",
        "orders",
        "order_items",
        "marketing_spend",
        "legacy_leads_2020",
    }
)

_SAFE_IDENT_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_SAFE_STEM_RE = re.compile(r"[^a-zA-Z0-9_-]+")


class WarehouseConnector(Protocol):
    """Minimal read-only warehouse interface consumed by agent tools and guardrails."""

    def get_schema_map(self) -> dict[str, set[str]]: ...
    def list_tables(self) -> list[dict[str, Any]]: ...
    def describe_table(self, table_name: str) -> dict[str, Any]: ...
    def profile_column(self, table_name: str, column_name: str) -> dict[str, Any]: ...
    def execute_readonly_sql(self, query: str, max_rows: int = MAX_SQL_ROWS) -> dict[str, Any]: ...
    def query_dataframe(self, query: str) -> pd.DataFrame: ...
    def export_query_to_parquet(self, query: str, output_name: str) -> dict[str, Any]: ...
    def ingest_csv_to_table(self, csv_filename: str, table_name: str) -> dict[str, Any]: ...


def _quote_ident(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def _to_json_value(val: Any) -> Any:
    if val is None:
        return None
    try:
        if pd.isna(val):
            return None
    except TypeError:
        pass
    if isinstance(val, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(val).strftime("%Y-%m-%d %H:%M:%S").removesuffix(" 00:00:00")
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.floating):
        return round(float(val), 6) if np.isfinite(val) else None
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, float):
        return round(val, 6) if np.isfinite(val) else None
    return val


def _df_to_preview_records(df: pd.DataFrame, max_rows: int) -> tuple[list[dict[str, Any]], int, bool]:
    total_rows = len(df)
    truncated = total_rows > max_rows
    preview = df.head(max_rows).copy()

    for col in preview.select_dtypes(include=["datetime", "datetimetz"]).columns:
        preview[col] = preview[col].astype(str).replace("NaT", None)
    preview = preview.where(pd.notnull(preview), None)

    records = [
        {k: _to_json_value(v) for k, v in row.items()}
        for row in preview.to_dict(orient="records")
    ]
    return records, total_rows, truncated


def _sanitize_parquet_filename(output_name: str) -> str:
    raw_name = os.path.basename(output_name.strip())
    stem = raw_name.removesuffix(".parquet")
    cleaned = _SAFE_STEM_RE.sub("_", stem).strip("_-")
    if not cleaned:
        cleaned = "query_slice"
    return f"{cleaned}.parquet"


def _write_dataframe_parquet(df: pd.DataFrame, output_name: str) -> dict[str, Any]:
    filename = _sanitize_parquet_filename(output_name)
    out_path = get_sandbox_dir() / filename
    df.to_parquet(out_path, index=False)
    return {
        "status": "success",
        "filename": filename,
        "filepath": str(out_path),
        "row_count": len(df),
        "columns": df.columns.tolist(),
    }


def _build_column_profile(
    table_name: str,
    column_name: str,
    series: pd.Series,
    total_rows: int,
) -> dict[str, Any]:
    null_count = int(series.isna().sum())
    null_pct = round(null_count / total_rows * 100.0, 2) if total_rows > 0 else 0.0
    distinct_count = int(series.nunique(dropna=True))

    profile: dict[str, Any] = {
        "table_name": table_name,
        "column_name": column_name,
        "dtype": str(series.dtype),
        "total_rows": total_rows,
        "null_count": null_count,
        "null_pct": null_pct,
        "distinct_count": distinct_count,
    }

    non_null = series.dropna()
    if non_null.empty:
        return profile

    if pd.api.types.is_datetime64_any_dtype(series):
        profile["min_date"] = _to_json_value(non_null.min())
        profile["max_date"] = _to_json_value(non_null.max())
    elif pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        profile["min"] = _to_json_value(non_null.min())
        profile["max"] = _to_json_value(non_null.max())
        profile["mean"] = _to_json_value(non_null.mean())
        profile["median"] = _to_json_value(non_null.median())
        profile["std"] = _to_json_value(non_null.std()) if len(non_null) > 1 else 0.0
    else:
        vc = non_null.astype(str).value_counts().head(10)
        profile["top_values"] = [{"value": str(k), "count": int(v)} for k, v in vc.items()]

    return profile


class DuckDBConnector:
    """Embedded DuckDB warehouse connector with read-only query isolation."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = Path(db_path).expanduser().resolve() if db_path else get_db_path()

    def _require_db_exists(self) -> None:
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"DuckDB warehouse not found at {self.db_path}. "
                "Run `uv run python scripts/seed_db.py` to create it."
            )

    def _connect_readonly(self) -> duckdb.DuckDBPyConnection:
        self._require_db_exists()
        conn = duckdb.connect(str(self.db_path), read_only=True)
        conn.execute("SET enable_external_access = false")
        return conn

    def _resolve_table_name(
        self,
        table_name: str,
        conn: duckdb.DuckDBPyConnection,
    ) -> tuple[str | None, list[str]]:
        available = [row[0] for row in conn.execute("SHOW TABLES").fetchall()]
        lookup = {name.lower(): name for name in available}
        return lookup.get(table_name.strip().lower()), sorted(available)

    def get_schema_map(self) -> dict[str, set[str]]:
        conn = self._connect_readonly()
        try:
            tables = [row[0] for row in conn.execute("SHOW TABLES").fetchall()]
            schema_map: dict[str, set[str]] = {}
            for tbl in tables:
                cols = conn.execute(f"DESCRIBE {_quote_ident(tbl)}").fetchall()
                schema_map[tbl.lower()] = {str(c[0]).lower() for c in cols}
            return schema_map
        finally:
            conn.close()

    def list_tables(self) -> list[dict[str, Any]]:
        conn = self._connect_readonly()
        try:
            tables = sorted(row[0] for row in conn.execute("SHOW TABLES").fetchall())
            summary: list[dict[str, Any]] = []
            for tbl in tables:
                quoted = _quote_ident(tbl)
                row_count = int(conn.execute(f"SELECT COUNT(*) FROM {quoted}").fetchone()[0])
                col_count = len(conn.execute(f"DESCRIBE {quoted}").fetchall())
                summary.append(
                    {
                        "table_name": tbl,
                        "row_count": row_count,
                        "column_count": col_count,
                    }
                )
            return summary
        finally:
            conn.close()

    def describe_table(self, table_name: str) -> dict[str, Any]:
        conn = self._connect_readonly()
        try:
            matched, available = self._resolve_table_name(table_name, conn)
            if not matched:
                return {
                    "error": f"Table '{table_name}' not found. Available tables: {available}"
                }
            quoted = _quote_ident(matched)
            row_count = int(conn.execute(f"SELECT COUNT(*) FROM {quoted}").fetchone()[0])
            desc_rows = conn.execute(f"DESCRIBE {quoted}").fetchall()
            columns = [
                {
                    "name": str(r[0]),
                    "type": str(r[1]),
                    "nullable": str(r[2]).upper() == "YES",
                }
                for r in desc_rows
            ]
            sample_df = conn.execute(f"SELECT * FROM {quoted} LIMIT 3").fetchdf()
            sample_rows, _, _ = _df_to_preview_records(sample_df, max_rows=3)
            return {
                "table_name": matched,
                "row_count": row_count,
                "columns": columns,
                "sample_rows": sample_rows,
            }
        finally:
            conn.close()

    def profile_column(self, table_name: str, column_name: str) -> dict[str, Any]:
        conn = self._connect_readonly()
        try:
            matched, available = self._resolve_table_name(table_name, conn)
            if not matched:
                return {
                    "error": f"Table '{table_name}' not found. Available tables: {available}"
                }
            quoted_tbl = _quote_ident(matched)
            cols = [str(r[0]) for r in conn.execute(f"DESCRIBE {quoted_tbl}").fetchall()]
            col_lookup = {c.lower(): c for c in cols}
            matched_col = col_lookup.get(column_name.strip().lower())
            if not matched_col:
                return {
                    "error": (
                        f"Column '{column_name}' not found in '{matched}'. "
                        f"Available columns: {cols}"
                    )
                }
            quoted_col = _quote_ident(matched_col)
            df = conn.execute(f"SELECT {quoted_col} FROM {quoted_tbl}").fetchdf()
            return _build_column_profile(matched, matched_col, df[matched_col], len(df))
        finally:
            conn.close()

    def query_dataframe(self, query: str) -> pd.DataFrame:
        conn = self._connect_readonly()
        try:
            return conn.execute(query).fetchdf()
        finally:
            conn.close()

    def execute_readonly_sql(self, query: str, max_rows: int = MAX_SQL_ROWS) -> dict[str, Any]:
        df = self.query_dataframe(query)
        records, total_rows, truncated = _df_to_preview_records(df, max_rows=max_rows)
        return {
            "results": records,
            "columns": df.columns.tolist(),
            "row_count": total_rows,
            "returned_rows": len(records),
            "truncated": truncated,
        }

    def export_query_to_parquet(self, query: str, output_name: str) -> dict[str, Any]:
        df = self.query_dataframe(query)
        return _write_dataframe_parquet(df, output_name)

    def ingest_csv_to_table(self, csv_filename: str, table_name: str) -> dict[str, Any]:
        self._require_db_exists()
        clean_table = table_name.strip()
        if not _SAFE_IDENT_RE.match(clean_table):
            return {
                "status": "error",
                "error": (
                    f"Invalid table name '{table_name}'. "
                    "Use only letters, digits, and underscores (starting with a letter or _)."
                ),
            }
        if clean_table.lower() in CORE_PROTECTED_TABLES:
            return {
                "status": "error",
                "error": (
                    f"Refusing to overwrite protected core warehouse table '{clean_table}'. "
                    "Choose a different table name."
                ),
            }

        safe_csv = os.path.basename(csv_filename.strip())
        csv_path = get_sandbox_dir() / safe_csv
        if not csv_path.exists():
            return {
                "status": "error",
                "error": f"CSV file '{safe_csv}' not found in sandbox ({get_sandbox_dir()}).",
            }

        df = pd.read_csv(csv_path)
        for col in df.columns:
            if "date" in col.lower() and not pd.api.types.is_numeric_dtype(df[col]):
                parsed = pd.to_datetime(df[col], errors="coerce")
                if parsed.notna().sum() >= max(1, int(len(df) * 0.8)):
                    df[col] = parsed

        quoted = _quote_ident(clean_table)
        conn = duckdb.connect(str(self.db_path), read_only=False)
        try:
            conn.register("_ingest_df", df)
            conn.execute(f"CREATE OR REPLACE TABLE {quoted} AS SELECT * FROM _ingest_df")
            conn.unregister("_ingest_df")
        finally:
            conn.close()

        return {
            "status": "success",
            "table_name": clean_table,
            "row_count": len(df),
            "columns": df.columns.tolist(),
        }


class PostgresConnector:
    """Optional PostgreSQL warehouse connector activated via DATABASE_URL."""

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url
        self._engine: Any = None

    def _get_engine(self) -> Any:
        if self._engine is not None:
            return self._engine
        try:
            from sqlalchemy import create_engine
        except ImportError as exc:
            raise ImportError(
                "SQLAlchemy is required for PostgreSQL connections."
            ) from exc

        try:
            self._engine = create_engine(self.database_url, pool_pre_ping=True)
            return self._engine
        except ModuleNotFoundError as exc:
            raise ImportError(
                "PostgreSQL driver missing. Install optional extra with: uv sync --extra postgres"
            ) from exc

    def _run_readonly_df(self, query: str) -> pd.DataFrame:
        from sqlalchemy import text

        engine = self._get_engine()
        with engine.connect() as conn:
            conn.execute(text("SET TRANSACTION READ ONLY"))
            conn.execute(text("SET LOCAL statement_timeout = '10000'"))
            return pd.read_sql_query(text(query), conn)

    def get_schema_map(self) -> dict[str, set[str]]:
        from sqlalchemy import inspect

        inspector = inspect(self._get_engine())
        schema_map: dict[str, set[str]] = {}
        for tbl in inspector.get_table_names(schema="public"):
            cols = inspector.get_columns(tbl, schema="public")
            schema_map[tbl.lower()] = {str(c["name"]).lower() for c in cols}
        return schema_map

    def list_tables(self) -> list[dict[str, Any]]:
        schema_map = self.get_schema_map()
        summary: list[dict[str, Any]] = []
        for tbl in sorted(schema_map):
            df = self._run_readonly_df(f"SELECT COUNT(*) AS n FROM {_quote_ident(tbl)}")
            summary.append(
                {
                    "table_name": tbl,
                    "row_count": int(df.iloc[0]["n"]),
                    "column_count": len(schema_map[tbl]),
                }
            )
        return summary

    def describe_table(self, table_name: str) -> dict[str, Any]:
        from sqlalchemy import inspect

        inspector = inspect(self._get_engine())
        available = sorted(inspector.get_table_names(schema="public"))
        lookup = {t.lower(): t for t in available}
        matched = lookup.get(table_name.strip().lower())
        if not matched:
            return {"error": f"Table '{table_name}' not found. Available tables: {available}"}

        cols_meta = inspector.get_columns(matched, schema="public")
        columns = [
            {
                "name": str(c["name"]),
                "type": str(c["type"]),
                "nullable": bool(c.get("nullable", True)),
            }
            for c in cols_meta
        ]
        row_count = int(
            self._run_readonly_df(f"SELECT COUNT(*) AS n FROM {_quote_ident(matched)}").iloc[0]["n"]
        )
        sample_df = self._run_readonly_df(f"SELECT * FROM {_quote_ident(matched)} LIMIT 3")
        sample_rows, _, _ = _df_to_preview_records(sample_df, max_rows=3)
        return {
            "table_name": matched,
            "row_count": row_count,
            "columns": columns,
            "sample_rows": sample_rows,
        }

    def profile_column(self, table_name: str, column_name: str) -> dict[str, Any]:
        schema_map = self.get_schema_map()
        key = table_name.strip().lower()
        if key not in schema_map:
            return {
                "error": f"Table '{table_name}' not found. Available tables: {sorted(schema_map)}"
            }
        col_key = column_name.strip().lower()
        if col_key not in schema_map[key]:
            return {
                "error": (
                    f"Column '{column_name}' not found in '{table_name}'. "
                    f"Available columns: {sorted(schema_map[key])}"
                )
            }
        df = self._run_readonly_df(
            f"SELECT {_quote_ident(col_key)} FROM {_quote_ident(key)}"
        )
        return _build_column_profile(key, col_key, df.iloc[:, 0], len(df))

    def query_dataframe(self, query: str) -> pd.DataFrame:
        return self._run_readonly_df(query)

    def execute_readonly_sql(self, query: str, max_rows: int = MAX_SQL_ROWS) -> dict[str, Any]:
        df = self.query_dataframe(query)
        records, total_rows, truncated = _df_to_preview_records(df, max_rows=max_rows)
        return {
            "results": records,
            "columns": df.columns.tolist(),
            "row_count": total_rows,
            "returned_rows": len(records),
            "truncated": truncated,
        }

    def export_query_to_parquet(self, query: str, output_name: str) -> dict[str, Any]:
        df = self.query_dataframe(query)
        return _write_dataframe_parquet(df, output_name)

    def ingest_csv_to_table(self, csv_filename: str, table_name: str) -> dict[str, Any]:
        _ = (csv_filename, table_name)
        return {
            "status": "error",
            "error": (
                "CSV ingestion is only enabled on the local DuckDB warehouse. "
                "Load external data into PostgreSQL using your database ETL pipeline."
            ),
        }


def get_connector() -> WarehouseConnector:
    """Return the active warehouse connector based on DATABASE_URL / DATA_DB_PATH."""
    database_url = get_database_url()
    if database_url:
        return PostgresConnector(database_url)
    return DuckDBConnector(get_db_path())
