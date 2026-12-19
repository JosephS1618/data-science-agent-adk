# Agent Guidelines (`AGENTS.md`)

This repository is an ADK-based multi-agent data engineering and statistical analysis system. Follow these conventions on every task in this workspace.

## Project Structure
- `app/config.py`: Runtime path and safety helpers (`get_sandbox_dir`, `get_db_path`, `MAX_SQL_ROWS`), intentionally decoupled from ADK/ML imports.
- `app/analysis_agent/`: Root supervisor agent and specialist sub-agents (`data_engineer`, `stats_agent`, `critic_agent`).
- `scripts/seed_db.py`: Deterministic generator for the local DuckDB warehouse (`data/warehouse.duckdb`) and backwards-compatible sandbox CSVs (`_sandbox/`).
- `tests/unit/`: Fast deterministic `pytest` suite covering config, seeding, SQL safety, statistical tools, and ADK `FunctionTool` declarations.

## Engineering Conventions
- **Environment & tooling:** Use `uv` (`uv sync`, `uv run pytest -v`, `uv run ruff check app scripts tests`). Never hardcode personal filesystem paths (always use `app/config.py` / env vars).
- **ADK compatibility:** Keep `google-adk` on 1.x until the Stage 3 migration is explicitly approved. Avoid `X | None` union parameter types in ADK tool signatures, and verify all tools via `FunctionTool`. Never change `ADK_MODEL` defaults unless explicitly requested.
- **Data & statistical rigor:** All SQL tools must remain read-only and row-capped; ML/statistical tools must avoid train/test leakage, scale distance-based features, validate inputs, and return JSON-serializable dicts.

## Documentation & Changelog Maintenance (Always Follow)
1. **Read `CHANGELOG.md`** at the start of a new session when resuming multi-stage overhaul work.
2. **Update `CHANGELOG.md`** after completing any stage or meaningful feature: append a concise entry with date, summary of what changed and why, key files touched, and verification results (`pytest` / `ruff`).
3. **Update module `README.md` files** (when present) whenever a change alters architecture, tool signatures, or setup steps. Keep docs concise (~20–30 lines) and avoid creating boilerplate READMEs in tiny subfolders.
