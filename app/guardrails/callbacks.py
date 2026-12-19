"""ADK before_tool_callback hooks enforcing deterministic SQL guardrails."""

from __future__ import annotations

from typing import Any

from google.adk.agents.context import Context
from google.adk.tools.base_tool import BaseTool

from app.db import get_connector

from .sql_guard import validate_sql

GUARDED_SQL_TOOLS = frozenset({"execute_sql_query", "materialize_query_to_parquet"})


def sql_guardrail_callback(
    tool: BaseTool,
    args: dict[str, Any],
    tool_context: Context,
) -> dict[str, Any] | None:
    """Validate SQL tool arguments before execution and record an audit trail in session state."""
    if tool.name not in GUARDED_SQL_TOOLS:
        return None

    query = str(args.get("query", ""))
    schema_map: dict[str, set[str]] | None = None
    try:
        schema_map = get_connector().get_schema_map()
    except FileNotFoundError:
        # Warehouse not seeded yet; still enforce syntax, DDL/DML, and external IO checks.
        schema_map = None

    result = validate_sql(query, schema_map=schema_map)

    events = list(tool_context.state.get("guardrail_events", []))
    events.append(
        {
            "tool": tool.name,
            "allowed": result.allowed,
            "tables": result.tables_referenced,
            "reason": result.reason,
        }
    )
    tool_context.state["guardrail_events"] = events

    if not result.allowed:
        return {
            "status": "blocked_by_guardrail",
            "error": result.reason,
            "tables_referenced": result.tables_referenced,
        }
    return None
