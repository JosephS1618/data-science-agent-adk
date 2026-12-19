# ADK Data Science & Engineering Agent

A multi-agent data engineering and statistical analysis system built on **Google ADK 2.0 Graph Workflows**, **DuckDB** (with optional **PostgreSQL**), deterministic **`sqlglot` AST guardrails**, **progressive-disclosure Agent Skills (`SkillToolset`)**, and **interactive Plotly chart artifacts**.

> **Status:** Stages 1–3 complete (working README through Stage 3; Stages 4–6 add RAG context, ADK eval harness + CI, and a Streamlit demo UI — see [ROADMAP.md](./ROADMAP.md)).

## Architecture

```mermaid
flowchart LR
    U["User Query"] --> C["prepare_context<br/>(Live Warehouse Schema)"]
    C --> P["planner_agent<br/>(AnalysisPlan Pydantic)"]
    P --> R{"route_plan"}
    R -->|sql_only| DE["data_engineer_agent<br/>(SQL + sql-analytics Skill)"]
    R -->|sql_then_modeling| DEP["data_engineer_prep_agent<br/>(Materialize Parquet Slice)"]
    R -->|modeling_only| ST["stats_agent<br/>(11 Stats/ML + 4 Plotly Tools + 3 Skills)"]
    DEP --> ST
    DE --> PV["prepare_verification<br/>(Trace + Guardrail Audit)"]
    ST --> PV
    DE -.->|before_tool_callback| G["sqlglot AST Guardrail<br/>(Read-Only + Schema + Join Policy)"]
    DEP -.->|before_tool_callback| G
    PV --> V["verifier_agent<br/>(VerificationVerdict Pydantic)"]
    V --> VG{"verification_gate<br/>(max_retries = 2)"}
    VG -->|retry_sql| DE
    VG -->|retry_modeling| ST
    VG -->|done| OUT["finalize_response<br/>(Text + Plotly Artifacts)"]
```

## Key Capabilities

- **ADK 2.0 Graph Workflow (`app/analysis_agent/workflow.py`):** Compile-time-validated directed graph with typed Pydantic handoffs (`AnalysisPlan`, `VerificationVerdict`) and a bounded retry loop (`MAX_RETRIES = 2`).
- **Live Warehouse Layer (`app/db/`):** Embedded **DuckDB** out of the box (`data/warehouse.duckdb`), plus an optional **PostgreSQL** connector via `DATABASE_URL` and `docker-compose.yml`.
- **Deterministic SQL Guardrails (`app/guardrails/`):** `sqlglot` AST validator wired into ADK's `before_tool_callback` enforcing single read-only `SELECT`/`WITH` statements, blocking DDL/DML and external I/O (`read_csv`, `read_parquet`, `glob`, `http_get`), verifying live table/column names, and enforcing temporal join governance (`legacy_leads_2020` vs. 2024–2025 operational tables).
- **Progressive-Disclosure Agent Skills (`SkillToolset`):** Four concise `SKILL.md` playbooks loaded lazily on demand (`sql-analytics`, `time-series-forecasting`, `classification-modeling`, `anomaly-root-cause`).
- **Statistical, ML & Visualization Toolkit (`stats_agent/`):** Backtested ARIMA/Holt-Winters forecasting with ADF stationarity checks, leak-free stratified classification (`XGBClassifier` with `GradientBoostingClassifier` fallback when macOS `libomp` is absent), scaled KMeans clustering, RFM segmentation, multivariate IsolationForest + Z-score anomaly detection, LDA topic modeling & n-grams, Pearson/Spearman correlation matrices, multi-predictor OLS regression, parameterized cohort retention, and interactive **Plotly** chart artifacts persisted via ADK's `ArtifactService` (and mirrored to `_sandbox/artifacts/`).

## Quickstart

```bash
# 1. Install dependencies (Python >= 3.11)
uv sync

# 2. Configure environment variables
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY

# 3. Seed the local DuckDB warehouse + backwards-compatible sandbox CSVs
uv run python scripts/seed_db.py

# 4. Launch the ADK Web UI
uv run adk web app
```

### Verification & Linting

```bash
uv run pytest -v
uv run ruff check app scripts tests
```

> **Optional PostgreSQL:** Install `uv sync --extra postgres`, run `docker compose up -d`, and set `DATABASE_URL` in `.env` (see [app/db/README.md](./app/db/README.md)).
> **macOS XGBoost Note:** If Homebrew `libomp` is not installed, `predict_probability` automatically falls back to `GradientBoostingClassifier` and reports `model_used`. Run `brew install libomp` to enable native `XGBClassifier`.

## Seeded Warehouse Schema

| Table | Period | Purpose |
| :--- | :--- | :--- |
| `customers` | 2024–2025 | 1,000 customers with segment, spend, support tickets, and learnable `churned` label |
| `products` | 2025 | 40 products across 5 categories with unit price and cost |
| `orders` | 2025 | ~7,954 orders with weekly seasonality, review text, and 3 planted anomalies (`2025-03-14`, `2025-07-15`, `2025-11-28`) |
| `order_items` | 2025 | ~13,905 line items linking orders to products |
| `marketing_spend` | 2025 | 365 daily spend, impression, and click records correlated with revenue |
| `legacy_leads_2020` | 2020–2021 | 500 legacy CRM leads (**blocked from joins/unions with 2024–2025 tables**) |

## Project Structure

- `app/config.py` — Centralized env-driven paths (`SANDBOX_DIR`, `DATA_DB_PATH`, `DATABASE_URL`) and `MAX_SQL_ROWS`.
- `app/db/` — `DuckDBConnector` (default) and optional `PostgresConnector`.
- `app/guardrails/` — `sqlglot` AST validator and ADK `before_tool_callback`.
- `app/analysis_agent/workflow.py` — ADK 2.0 `Workflow` graph, planner, and bounded verifier gate.
- `app/analysis_agent/skills/` — Progressive-disclosure `SKILL.md` playbooks via `SkillToolset`.
- `app/analysis_agent/data_engineer/` — Schema discovery, profiling, guarded SQL, Parquet materialization, and CSV ingestion tools.
- `app/analysis_agent/stats_agent/` — Statistical/ML tools (`tools.py`) and Plotly artifact tools (`viz_tools.py`).
- `scripts/seed_db.py` — Deterministic warehouse and CSV generator.
- `tests/unit/` — Automated `pytest` suite covering config, seeding, DB layer, SQL guardrails, stats/viz tools, skills, and ADK 2.0 workflow routing/retries.

## Roadmap & Changelog

- Planned stages (Semantic/Incident RAG, ADK Eval Harness + CI, Streamlit UI): [ROADMAP.md](./ROADMAP.md)
- Completed milestone history and verification logs: [CHANGELOG.md](./CHANGELOG.md)
