# Agent Guidelines (`AGENTS.md`)

This repository is an ADK 2.0 multi-agent data engineering and statistical analysis system. Follow these conventions on every task in this workspace.

## Project Structure
- `app/config.py`: Runtime path and safety helpers (`get_sandbox_dir`, `get_db_path`, `get_database_url`, `MAX_SQL_ROWS`), intentionally decoupled from ADK/ML imports.
- `app/db/`: Warehouse connector abstraction (`DuckDBConnector` default, optional `PostgresConnector` via `DATABASE_URL` / `docker-compose.yml`).
- `app/guardrails/`: Deterministic `sqlglot` AST SQL validator and ADK `before_tool_callback` (`sql_guardrail_callback`) with session audit logging.
- `app/analysis_agent/`: ADK 2.0 Graph `Workflow` (`workflow.py`), typed Pydantic schemas (`schemas.py`), progressive-disclosure `SkillToolset` playbooks (`skills/`, `skills_loader.py`), and specialist agents (`data_engineer`, `stats_agent` + `viz_tools.py`, `critic_agent`/`verifier_agent`).
- `scripts/seed_db.py`: Deterministic generator for the local DuckDB warehouse (`data/warehouse.duckdb`) and backwards-compatible sandbox CSVs (`_sandbox/`).
- `tests/unit/`: Fast deterministic `pytest` suite covering config, seeding, DB layer, SQL guardrails, statistical/Plotly tools, skills, ADK 2.0 workflow routing/retries, and `FunctionTool` declarations.

## Engineering Conventions
- **Environment & tooling:** Use `uv` (`uv sync`, `uv run pytest -v`, `uv run ruff check app scripts tests`). Never hardcode personal filesystem paths (always use `app/config.py` / env vars).
- **ADK 2.0 compatibility:** Requires `google-adk>=2.0.0` (verified `2.17.1`). Conditional `Workflow` edges must use 2-tuple dict syntax `(node, {"route": target})`. Avoid `X | None` union parameter types in LLM-exposed ADK tool signatures, and verify all tools via `FunctionTool`. Never change `ADK_MODEL` defaults unless explicitly requested.
- **Data & statistical rigor:** All SQL tools must remain read-only and row-capped; ML/statistical tools must avoid train/test leakage, scale distance-based features, validate inputs, and return JSON-serializable dicts.

## Documentation & Changelog Maintenance (Always Follow)
1. **Read `CHANGELOG.md`** at the start of a new session when resuming multi-stage overhaul work.
2. **Update `CHANGELOG.md`** after completing any stage or meaningful feature: append a concise entry with date, summary of what changed and why, key files touched, and verification results (`pytest` / `ruff`).
3. **Update `ROADMAP.md` and `README.md`** (and module `README.md` files when present) whenever a stage completes or changes architecture, tool signatures, or setup steps. Keep docs concise and avoid boilerplate READMEs in tiny subfolders.
