# Database Layer (`app/db/`)

Provides a unified, read-only-by-default warehouse connector consumed by `data_engineer`, `stats_agent`, and the SQL guardrails.

## Backends
- **DuckDB (default):** Connects to `DATA_DB_PATH` (`./data/warehouse.duckdb`). Seed locally with `uv run python scripts/seed_db.py`.
- **PostgreSQL (optional):** Set `DATABASE_URL` (see `.env.example`), install `uv sync --extra postgres`, and optionally start Postgres with `docker compose up -d`.

## Entry Points
- `get_connector()`: Returns `PostgresConnector` when `DATABASE_URL` is set, otherwise `DuckDBConnector`.
- `get_schema_map()` / `list_tables()` / `describe_table()` / `profile_column()`: Dynamic warehouse discovery and column profiling.
- `execute_readonly_sql()` / `query_dataframe()` / `export_query_to_parquet()`: Sandboxed read-only queries (`SET enable_external_access = false` on DuckDB; `SET TRANSACTION READ ONLY` + `statement_timeout = 10s` on Postgres) capped at `MAX_SQL_ROWS = 500` for LLM previews.
- `ingest_csv_to_table()`: Local DuckDB ingestion for sandbox CSVs while protecting `CORE_PROTECTED_TABLES`.

## Invariants
- Always close DuckDB connections inside `try/finally` so read-only and write connections never contend in the same process.
- Pair SQL execution with `app/guardrails/sql_guard.py` before running model-generated queries.
