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
