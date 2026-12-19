# Project Overhaul Roadmap

Six-stage plan to turn this ADK multi-agent prototype into a production-minded data engineering and AI engineering portfolio project. See [CHANGELOG.md](./CHANGELOG.md) for completed stage summaries and verification results.

## Progress Overview

- [x] **Stage 1 — Foundation, Reproducibility & Statistical Bug Fixes** *(committed & pushed: `a52c7d7`)*
- [x] **Stage 2 — Database Warehouse Layer & Deterministic SQL Guardrails** *(verified locally, pending commit)*
- [x] **Stage 3 — Agent Architecture Redesign, Skills & Chart Artifacts** *(ADK 2.0 Graph Workflow + `SkillToolset` + Plotly Artifacts)*
- [ ] **Stage 4 — Semantic Layer & Incident Context RAG**
- [ ] **Stage 5 — Evaluation Harness, Observability & CI**
- [ ] **Stage 6 — Simple Interactive UI & Portfolio Polish**

---

## Stage Details

### Stage 1 — Foundation, Reproducibility & Statistical Bug Fixes
- Replace hardcoded local paths with centralized env-driven helpers (`app/config.py`).
- Add deterministic `scripts/seed_db.py` generating a 6-table DuckDB warehouse (`customers`, `products`, `orders`, `order_items`, `marketing_spend`, `legacy_leads_2020`) plus backwards-compatible sandbox CSVs.
- Fix data-cleaning datetime corruption and statistical/ML bugs across all 11 tools (holdout backtesting, leak-free train/test split with `GradientBoostingClassifier` fallback when `libomp` is absent, feature scaling, multivariate anomaly detection, multi-predictor OLS, parameterized cohort retention).
- Add `pytest` unit test suite and `ruff` linting.

### Stage 2 — Database Warehouse Layer & Deterministic SQL Guardrails
- Add unified warehouse connector abstraction (`app/db/`) with embedded DuckDB default and optional PostgreSQL profile (`DATABASE_URL`, `docker-compose.yml`).
- Add dynamic warehouse discovery and profiling tools (`list_tables`, `describe_table`, `profile_column`, `materialize_query_to_parquet`, `ingest_csv_to_table`).
- Replace prompt-only SQL checks with deterministic `sqlglot` AST guardrails (`app/guardrails/`) wired into ADK's `before_tool_callback`, including temporal join governance (`legacy_leads_2020` vs. 2025 operational tables) and session audit logging.
- Expand unit tests to cover the DB layer, guardrails, and ADK `FunctionTool` declarations (54 passing tests).

### Stage 3 — Agent Architecture Redesign, Skills & Chart Artifacts
- Refactor the bypassed Supervisor → Sub-Agent → Critic loop into bounded, reliable orchestration (Planner → SQL / Modeling Specialists → Pydantic Semantic Verifier with `max_retries=2`).
  - *Open decision:* stay on ADK 1.x (`SequentialAgent`/`ParallelAgent`/`LoopAgent` + `AgentTool`) vs. opt into ADK 2.0+ Graph `Workflow`.
- Add progressive-disclosure agent skills (`SkillToolset` + `skills/*/SKILL.md`): `time-series-forecasting`, `classification-modeling`, `anomaly-root-cause`, `sql-analytics`.
- Add Plotly chart generation tools persisted as ADK Artifacts.

### Stage 4 — Semantic Layer & Incident Context RAG
- Add `knowledge/` with KPI/metric definitions, table docs, golden SQL examples, and synthetic business event notes (outages, promos, pricing changes aligned with planted 2025 anomalies).
- Build a lightweight local retriever (`retrieve_business_context`) using DuckDB `vss` or ChromaDB.
- Wire an end-to-end root-cause workflow: anomaly detection → SQL segment breakdown → RAG context retrieval → cited executive summary.

### Stage 5 — Evaluation Harness, Observability & CI
- Expand `tests/eval/` from 1 case to 15–20 ADK eval cases (SQL accuracy, tool selection, adversarial guardrail rejections, RAG root-cause synthesis, hallucination checks).
- Add structured trace/metrics logging (latency, tool calls, guardrail blocks, retry count) and optional OpenTelemetry export.
- Add GitHub Actions CI running `ruff` and `pytest`.

### Stage 6 — Simple Interactive UI & Portfolio Polish
- Build a lightweight Streamlit frontend (`ui/app.py`) with chat, inline Plotly artifacts, sortable DataFrames, CSV upload, and an expandable execution trace / SQL / governance inspector.
- Add a crisp root `README.md` with project overview, Mermaid architecture diagram, eval benchmark table, 1-command local setup, and a demo screenshot/GIF.
