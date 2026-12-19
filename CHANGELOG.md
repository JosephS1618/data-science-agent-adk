# Changelog

All notable stage milestones and architectural updates for this project are recorded here.

## [2026-12-18] — Stage 1: Foundation, Reproducibility & Statistical Bug Fixes
**Why:** Make the repository clone-and-run clean (removing hardcoded local paths), add a reproducible multi-table warehouse seed script, fix data-cleaning and statistical/ML red flags, and establish automated unit tests and linting.

### Key Changes
- **Config & Packaging:** Added `app/config.py` (`get_sandbox_dir`, `get_db_path`, `MAX_SQL_ROWS`), `.env.example`, `pyproject.toml` (`requires-python >= 3.11`, `google-adk>=1.0.0,<2.0.0`, `pytest` + `ruff` dev deps), synced `requirements.txt`, updated `.gitignore` for `data/*.duckdb*`, and exported `agent` in `app/analysis_agent/__init__.py`.
- **Deterministic Seeding (`scripts/seed_db.py`):** Generates a 6-table DuckDB warehouse (`customers`, `products`, `orders`, `order_items`, `marketing_spend`, `legacy_leads_2020`) with weekly seasonality, 3 planted anomalies (`2025-03-14`, `2025-07-15`, `2025-11-28`), and backwards-compatible sandbox CSVs (`sample.csv`, `customers-1000.csv`).
- **Data Engineer Tools (`app/analysis_agent/data_engineer/tools.py`):** Removed hardcoded `SANDBOX_DIR`, fixed datetime dtype corruption during customer cleaning, materialized DuckDB temp tables before `SET enable_external_access = false`, blocked DDL/DML keywords, and capped SQL previews at 500 rows.
- **Statistical & ML Tools (`app/analysis_agent/stats_agent/tools.py`):**
  - `forecast_time_series`: chronological sort, ADF stationarity test, holdout backtest across ARIMA AIC grid + Holt-Winters (`seasonal_periods=7`), forecast dates + 95% CI/PI.
  - `predict_probability`: stratified train/test split, `ColumnTransformer` + `Pipeline`, held-out binary/multiclass metrics + top 10 feature importances, lazy `xgboost` import with `GradientBoostingClassifier` fallback when macOS `libomp` is absent.
  - `cluster_entities`: `StandardScaler` + `KMeans` + `silhouette_score` + original-scale cluster centers.
  - `detect_anomalies_isolation_forest`: multivariate `metric_cols`, `StandardScaler`, returns top 20 anomalous rows.
  - `run_linear_regression`: multi-predictor OLS with adjusted R², F-stat, 95% CIs, and causation note.
  - `generate_cohort_retention_matrix`: parameterized `entity_col` (removed hardcoded `'customer_id'`), returns counts and retention %.
  - Hardened `calculate_rfm_scores`, `calculate_z_scores`, `calculate_correlation_matrix`, `extract_topics`, and `get_top_ngrams`.
- **Tests & Workflow Docs:** Added 22 unit tests under `tests/unit/` (including ADK `FunctionTool` declaration checks) plus `AGENTS.md` and `CHANGELOG.md`.

### Verification
- `uv sync` — passed (`google-adk==1.32.0`, `duckdb==1.5.2`)
- `uv run python scripts/seed_db.py` — passed (6 DuckDB tables + 2 CSVs)
- `uv run pytest -v` — 22 passed, 0 failed
- `uv run ruff check app scripts tests` — All checks passed

## [2026-12-18] — Stage 2: Database Warehouse Layer & Deterministic SQL Guardrails
**Why:** Replace CSV-only data access with a live DuckDB/PostgreSQL warehouse layer, enable dynamic schema discovery/profiling and SQL-to-Parquet materialization, and move SQL/schema/temporal-join safety from probabilistic LLM prompts into deterministic `sqlglot` AST guardrails wired into ADK's `before_tool_callback`.

### Key Changes
- **Dependencies & Postgres Profile:** Added `sqlglot>=26.0` (optional `postgres` extra with `psycopg[binary]>=3.2`), synced `requirements.txt`, added `get_database_url()` in `app/config.py`, updated `.env.example`, and added optional `docker-compose.yml` (`postgres:16-alpine`).
- **Warehouse Layer (`app/db/`):** Added `DuckDBConnector` (default, read-only queries with `SET enable_external_access = false`, safe CSV ingestion protecting `CORE_PROTECTED_TABLES`) and optional `PostgresConnector` (`SET TRANSACTION READ ONLY` + `statement_timeout = 10s`), plus `app/db/README.md`.
- **SQL Guardrails (`app/guardrails/`):** Added `validate_sql()` (`sqlglot` AST validation: single read-only `SELECT`/`WITH`/set op, DDL/DML & external I/O function blocking, live schema table/column verification, and `legacy_leads_2020` temporal join governance) and `sql_guardrail_callback()` logging audit entries into `tool_context.state["guardrail_events"]`.
- **Agent & Tool Wiring:** Added `list_tables`, `describe_table`, `profile_column`, `materialize_query_to_parquet`, and `ingest_csv_to_table` to `data_engineer`, attached `before_tool_callback=sql_guardrail_callback`, updated `stats_agent`'s `load_parquet()` to also read live warehouse tables directly, and updated agent instructions dynamically while keeping `ADK_MODEL` unchanged.
- **Tests & Docs:** Added `tests/unit/test_sql_guardrail.py` and `tests/unit/test_db_layer.py`, updated existing unit tests (54 total), and updated `AGENTS.md`.

### Verification
- `git push origin main` — pushed Stage 1 (`a52c7d7`)
- `uv sync` — passed (`sqlglot==30.41.0`, `google-adk==1.32.0`)
- `uv run python scripts/seed_db.py` — passed (6 DuckDB tables + 2 CSVs)
- `uv run pytest -v` — 54 passed, 0 failed
- `uv run ruff check app scripts tests` — All checks passed

## [2026-12-18] — Stage 3: ADK 2.0 Graph Workflow, `SkillToolset`, Plotly Artifacts & README
**Why:** Replace the bypassed Supervisor → Sub-Agent → Critic transfer loop with a compile-time-validated ADK 2.0 Graph `Workflow` with bounded retries (`MAX_RETRIES = 2`), adopt progressive-disclosure `SkillToolset` playbooks, persist interactive Plotly chart artifacts, and provide a current root `README.md`.

### Key Changes
- **ADK 2.0 & Plotly Upgrade:** Upgraded `google-adk>=2.0.0` (installed `2.17.1`) and added `plotly>=6.0` (installed `7.2.0`) in `pyproject.toml` and `requirements.txt`.
- **Graph Workflow & Schemas (`app/analysis_agent/workflow.py`, `schemas.py`, `agent.py`):** Implemented `AnalysisPlan` and `VerificationVerdict` Pydantic schemas, `prepare_context`, `planner_agent`, `route_plan` (2-tuple dict conditional edges), distinct `data_engineer_agent` / `data_engineer_prep_agent` nodes, `stats_agent`, `prepare_verification`, `verifier_agent`, bounded `verification_gate` (`MAX_RETRIES = 2`), and `finalize_response` (emitting both UI `Content` and `output` events).
- **Progressive-Disclosure Skills (`app/analysis_agent/skills/`, `skills_loader.py`):** Added 4 lazy-loaded `SKILL.md` playbooks (`sql-analytics`, `time-series-forecasting`, `classification-modeling`, `anomaly-root-cause`) wired into `data_engineer` and `stats_agent` via `SkillToolset`.
- **Plotly Chart Artifacts (`app/analysis_agent/stats_agent/viz_tools.py`):** Added `plot_forecast_chart`, `plot_anomaly_timeline`, `plot_cohort_heatmap`, and `plot_feature_importance`, persisted via `tool_context.save_artifact(...)` and mirrored to `_sandbox/artifacts/`.
- **Agent & Guardrail Updates:** Updated `app/guardrails/callbacks.py` to ADK 2.0 unified `Context`, retired manual Runner-in-a-tool `invoke_critic_agent`, and updated `ADK_MODEL` unchanged.
- **Tests & Docs:** Added `tests/unit/test_workflow_graph.py` (direct node + deterministic `InMemoryRunner` happy-path, retry, and cap tests) and `tests/unit/test_skills_and_viz.py`; expanded `tests/unit/test_stats_tools.py` to verify all 22 `FunctionTool` declarations; created root `README.md` and updated `AGENTS.md` and `ROADMAP.md`.

### Verification
- `uv sync` — passed (`google-adk==2.17.1`, `plotly==7.2.0`)
- `uv run python scripts/seed_db.py` — passed (6 DuckDB tables + 2 CSVs)
- `uv run pytest -v` — 62 passed, 0 failed
- `uv run ruff check app scripts tests` — All checks passed


