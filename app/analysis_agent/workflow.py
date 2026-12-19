"""ADK 2.0 Graph Workflow orchestrating planner, specialists, and bounded verifier retries."""

from __future__ import annotations

import os
from typing import Any

from google.adk.agents import LlmAgent
from google.adk.agents.context import Context
from google.adk.events.event import Event
from google.adk.workflow import START, Workflow
from google.genai import types

from app.db import get_connector

from .critic_agent.agent import verifier_agent
from .data_engineer.agent import data_engineer_agent, data_engineer_prep_agent
from .schemas import AnalysisPlan, VerificationVerdict
from .stats_agent.agent import stats_agent

MODEL = os.getenv("ADK_MODEL", "gemini-2.0-flash")
MAX_RETRIES = 2

planner_instruction = """
You are the Planner/Router for a Multi-Agent Data Engineering & Statistical Analysis Workflow.
Classify the user's request and emit a structured `AnalysisPlan`.

**User Request:** {user_query}
**Available Warehouse Tables:** {warehouse_schema}

**Routing Rules:**
- `sql_only`: Aggregations, filtering, counts, rankings, joins, data profiling, or schema Q&A.
- `modeling_only`: Statistical/ML analysis on a single existing warehouse table (e.g., churn
  prediction on `customers`, clustering, NLP on `orders.review_text`, cohort retention).
- `sql_then_modeling`: Statistical/ML analysis requiring a joined, aggregated, or filtered slice
  first (e.g., forecasting daily revenue from `orders`, regressing daily revenue vs.
  `marketing_spend`, or anomaly detection on daily totals).

Remember: `legacy_leads_2020` (2020–2021) MUST NEVER be joined or correlated with 2024–2025 tables.
Populate `sql_task`, `modeling_task`, and `target_tables` clearly for downstream specialists.
"""

planner_agent = LlmAgent(
    model=MODEL,
    name="planner_agent",
    description="Classifies analytical requests and routes to SQL, modeling, or prep+modeling.",
    instruction=planner_instruction,
    output_schema=AnalysisPlan,
    output_key="analysis_plan",
)


def _extract_text(payload: Any) -> str:
    """Safely extract readable text from Content, dict, list, or plain values."""
    if payload is None:
        return ""
    if isinstance(payload, str):
        return payload.strip()
    if isinstance(payload, types.Content):
        parts = [p.text for p in (payload.parts or []) if getattr(p, "text", None)]
        return "\n".join(parts).strip()
    if hasattr(payload, "model_dump"):
        return str(payload.model_dump())
    return str(payload).strip()


def _format_schema_summary() -> str:
    """Read live table/column summary from the active warehouse connector."""
    try:
        schema_map = get_connector().get_schema_map()
    except FileNotFoundError:
        return "Warehouse not seeded yet. Run `uv run python scripts/seed_db.py`."
    except Exception as exc:  # noqa: BLE001 - surface connection issue inside prompt context
        return f"Schema discovery unavailable: {exc}"

    lines = []
    for table in sorted(schema_map):
        cols = ", ".join(sorted(schema_map[table]))
        lines.append(f"- `{table}`: {cols}")
    return "\n".join(lines) if lines else "No tables found in warehouse."


def prepare_context(node_input: Any) -> Event:
    """Initialize workflow state with user query and live warehouse schema summary."""
    user_query = _extract_text(node_input)
    schema_text = _format_schema_summary()
    return Event(
        output=f"User Request:\n{user_query}\n\nWarehouse Schema:\n{schema_text}",
        state={
            "user_query": user_query,
            "warehouse_schema": schema_text,
            "retry_count": 0,
            "retry_feedback": "",
            "retry_exhausted": False,
            "sql_task": "",
            "modeling_task": "",
            "last_execution_output": "",
            "last_executed_agent": "",
            "guardrail_events": [],
        },
    )


def route_plan(ctx: Context, node_input: Any) -> Event:
    """Emit a deterministic conditional route edge from the structured AnalysisPlan."""
    raw = node_input if node_input is not None else ctx.state.get("analysis_plan")
    plan = raw if isinstance(raw, AnalysisPlan) else AnalysisPlan.model_validate(raw)

    target_agent = "sql" if plan.route == "sql_only" else "modeling"
    task_summary = (
        f"Plan Route: {plan.route}\n"
        f"Tables: {', '.join(plan.target_tables)}\n"
        f"SQL Task: {plan.sql_task}\n"
        f"Modeling Task: {plan.modeling_task}"
    )
    return Event(
        output=task_summary,
        route=plan.route,
        state={
            "analysis_plan": plan.model_dump(),
            "sql_task": plan.sql_task,
            "modeling_task": plan.modeling_task,
            "last_executed_agent": target_agent,
        },
    )


def prepare_verification(ctx: Context, node_input: Any) -> Event:
    """Package execution output, plan, and guardrail audit trail for verifier_agent."""
    output_text = _extract_text(node_input)
    guardrail_events = ctx.state.get("guardrail_events", [])
    retry_count = int(ctx.state.get("retry_count", 0))
    plan = ctx.state.get("analysis_plan", {})
    user_query = ctx.state.get("user_query", "")

    payload = (
        f"Original User Request:\n{user_query}\n\n"
        f"Analysis Plan:\n{plan}\n\n"
        f"Retry Attempt Count: {retry_count}\n"
        f"SQL Guardrail Audit Events:\n{guardrail_events}\n\n"
        f"Sub-Agent Execution Output:\n{output_text}"
    )
    return Event(
        output=payload,
        state={"last_execution_output": output_text},
    )


def verification_gate(ctx: Context, node_input: Any) -> Event:
    """Route approved results to finalize_response, or bounce rejected traces within MAX_RETRIES."""
    raw = node_input if node_input is not None else ctx.state.get("verification_verdict")
    verdict = (
        raw if isinstance(raw, VerificationVerdict) else VerificationVerdict.model_validate(raw)
    )

    if verdict.approved:
        return Event(
            output=verdict.model_dump(),
            route="done",
            state={
                "verification_verdict": verdict.model_dump(),
                "retry_exhausted": False,
            },
        )

    current_retries = int(ctx.state.get("retry_count", 0))
    if current_retries < MAX_RETRIES:
        next_retries = current_retries + 1
        if verdict.retry_target == "sql":
            retry_route = "retry_sql"
        elif verdict.retry_target == "modeling":
            retry_route = "retry_modeling"
        else:
            last_agent = ctx.state.get("last_executed_agent", "modeling")
            retry_route = "retry_sql" if last_agent == "sql" else "retry_modeling"

        issues_text = "\n".join(f"- {issue}" for issue in verdict.issues) or "- Verifier rejected output."
        retry_feedback = (
            f"Verifier rejected previous attempt ({next_retries}/{MAX_RETRIES}).\n"
            f"Issues:\n{issues_text}\n"
            f"Actionable Hint: {verdict.retry_hint}"
        )
        return Event(
            output=retry_feedback,
            route=retry_route,
            state={
                "retry_count": next_retries,
                "retry_feedback": retry_feedback,
                "verification_verdict": verdict.model_dump(),
                "last_executed_agent": "sql" if retry_route == "retry_sql" else "modeling",
            },
        )

    return Event(
        output=verdict.model_dump(),
        route="done",
        state={
            "verification_verdict": verdict.model_dump(),
            "retry_exhausted": True,
        },
    )


def finalize_response(ctx: Context, node_input: Any):
    """Emit user-facing Content event (for ADK Web UI) and structured output event."""
    raw = node_input if node_input is not None else ctx.state.get("verification_verdict")
    verdict_dict = (
        raw.model_dump()
        if isinstance(raw, VerificationVerdict)
        else (raw if isinstance(raw, dict) else {})
    )
    summary = str(
        verdict_dict.get("final_summary") or ctx.state.get("last_execution_output") or ""
    ).strip()

    if ctx.state.get("retry_exhausted"):
        issues = verdict_dict.get("issues") or []
        if issues:
            bullets = "\n".join(f"- {i}" for i in issues)
            summary += (
                f"\n\n> **Governance Note:** Maximum verifier retries ({MAX_RETRIES}) were "
                f"reached with remaining review items:\n{bullets}"
            )
        else:
            summary += (
                f"\n\n> **Governance Note:** Maximum verifier retries ({MAX_RETRIES}) were "
                "reached before full approval."
            )

    yield Event(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text=summary)],
        )
    )
    yield Event(output=summary)


def build_analysis_workflow(
    planner: Any = None,
    data_engineer: Any = None,
    data_engineer_prep: Any = None,
    stats: Any = None,
    verifier: Any = None,
) -> Workflow:
    """Compile the ADK 2.0 graph workflow (injectable nodes enable deterministic tests)."""
    planner_node = planner if planner is not None else planner_agent
    de_node = data_engineer if data_engineer is not None else data_engineer_agent
    de_prep_node = data_engineer_prep if data_engineer_prep is not None else data_engineer_prep_agent
    stats_node = stats if stats is not None else stats_agent
    verifier_node = verifier if verifier is not None else verifier_agent

    return Workflow(
        name="analysis_workflow",
        edges=[
            (START, prepare_context),
            (prepare_context, planner_node),
            (planner_node, route_plan),
            (
                route_plan,
                {
                    "sql_only": de_node,
                    "modeling_only": stats_node,
                    "sql_then_modeling": de_prep_node,
                },
            ),
            (de_prep_node, stats_node),
            (de_node, prepare_verification),
            (stats_node, prepare_verification),
            (prepare_verification, verifier_node),
            (verifier_node, verification_gate),
            (
                verification_gate,
                {
                    "retry_sql": de_node,
                    "retry_modeling": stats_node,
                    "done": finalize_response,
                },
            ),
        ],
    )
