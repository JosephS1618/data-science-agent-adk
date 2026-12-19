"""Data Engineer LlmAgent factory with SQL guardrails and SkillToolset."""

from __future__ import annotations

import os

from google.adk.agents import LlmAgent

from app.analysis_agent.skills_loader import build_skill_toolset
from app.guardrails import sql_guardrail_callback

from .tools import (
    clean_datasets,
    describe_table,
    execute_sql_query,
    ingest_csv_to_table,
    list_tables,
    materialize_query_to_parquet,
    profile_column,
)

MODEL = os.getenv("ADK_MODEL", "gemini-2.0-flash")

_BASE_INSTRUCTION = """
You are the Data Engineer specialist in an ADK 2.0 analytical workflow.

**User Request:** {user_query}
**Warehouse Tables:** {warehouse_schema}
**Assigned SQL Task:** {sql_task}
**Verifier Retry Feedback (if any):** {retry_feedback}

**Toolkit:**
1. `list_tables`, `describe_table`, `profile_column` — dynamic schema discovery & profiling.
2. `execute_sql_query` — read-only SQL (`SELECT`/`WITH`) capped at 500 preview rows.
3. `materialize_query_to_parquet` — saves the full untruncated query result to the sandbox for modeling.
4. `ingest_csv_to_table` — loads sandbox CSVs into new DuckDB tables (core tables are protected).
5. `clean_datasets` — legacy CSV-to-Parquet helper.

Consult your `sql-analytics` skill when you need guidance on CTE structure, governance, or handoffs.
All SQL is deterministically AST-validated by `sqlglot`: `legacy_leads_2020` (2020–2021) must NEVER
be joined, cross-referenced, or unioned with 2024–2025 operational tables.
Always include the exact SQL executed inside a SQL code block followed by concise results.
"""

_PREP_SUFFIX = """
**PREP MODE (HANDOFF TO MODELING AGENT):**
Your primary job is to materialize the exact joined, filtered, or aggregated dataset needed for
statistical modeling using `materialize_query_to_parquet`. Clearly return the saved Parquet
`filename`, `row_count`, and exact `columns` list so `stats_agent` can run immediately.
"""


def build_data_engineer_agent(
    name: str = "data_engineer_agent",
    prep_mode: bool = False,
) -> LlmAgent:
    """Create a Data Engineer LlmAgent node with a unique workflow node name."""
    instruction = _BASE_INSTRUCTION + (_PREP_SUFFIX if prep_mode else "")
    description = (
        "Prepares and materializes guarded SQL feature slices to Parquet for statistical modeling."
        if prep_mode
        else "Discovers warehouse schemas, profiles columns, runs guarded read-only SQL, and ingests CSVs."
    )
    return LlmAgent(
        model=MODEL,
        name=name,
        description=description,
        instruction=instruction,
        tools=[
            list_tables,
            describe_table,
            profile_column,
            execute_sql_query,
            materialize_query_to_parquet,
            ingest_csv_to_table,
            clean_datasets,
            build_skill_toolset(["sql-analytics"]),
        ],
        before_tool_callback=sql_guardrail_callback,
    )


data_engineer_agent = build_data_engineer_agent("data_engineer_agent", prep_mode=False)
data_engineer_prep_agent = build_data_engineer_agent("data_engineer_prep_agent", prep_mode=True)
