import asyncio
from pathlib import Path
from types import SimpleNamespace

from google.adk.apps import App
from google.adk.runners import InMemoryRunner
from google.adk.workflow import Workflow
from google.genai import types

from app.analysis_agent import agent as root_module
from app.analysis_agent.schemas import AnalysisPlan, VerificationVerdict
from app.analysis_agent.workflow import (
    MAX_RETRIES,
    build_analysis_workflow,
    finalize_response,
    prepare_context,
    prepare_verification,
    route_plan,
    verification_gate,
)
from scripts.seed_db import seed_all


def _run_workflow_with_message(wf: Workflow, text: str) -> tuple[list, dict]:
    async def _go():
        test_app = App(name="test_wf_app", root_agent=wf)
        runner = InMemoryRunner(app=test_app)
        session = await runner.session_service.create_session(
            app_name="test_wf_app", user_id="tester"
        )
        events = []
        async for ev in runner.run_async(
            user_id="tester",
            session_id=session.id,
            new_message=types.Content(role="user", parts=[types.Part.from_text(text=text)]),
        ):
            events.append(ev)
        updated = await runner.session_service.get_session(
            app_name="test_wf_app", user_id="tester", session_id=session.id
        )
        return events, dict(updated.state)

    return asyncio.run(_go())


def test_root_agent_is_adk2_workflow_and_app():
    assert isinstance(root_module.root_agent, Workflow)
    assert isinstance(root_module.app, App)
    assert root_module.app.name == "analysis_agent"


def test_workflow_node_helpers_directly(monkeypatch, tmp_path: Path):
    db_path = tmp_path / "warehouse.duckdb"
    sandbox_dir = tmp_path / "sandbox"
    seed_all(db_path=db_path, sandbox_dir=sandbox_dir)
    monkeypatch.setenv("DATA_DB_PATH", str(db_path))
    monkeypatch.setenv("SANDBOX_DIR", str(sandbox_dir))
    monkeypatch.delenv("DATABASE_URL", raising=False)

    # prepare_context initializes all state keys
    content = types.Content(role="user", parts=[types.Part.from_text(text="Total revenue?")])
    ctx_ev = prepare_context(content)
    assert ctx_ev.actions.state_delta["user_query"] == "Total revenue?"
    assert "orders" in ctx_ev.actions.state_delta["warehouse_schema"]
    assert ctx_ev.actions.state_delta["retry_count"] == 0

    # route_plan emits deterministic route
    ctx = SimpleNamespace(state=dict(ctx_ev.actions.state_delta))
    plan = AnalysisPlan(
        route="sql_only",
        reasoning="Simple aggregation",
        sql_task="Sum revenue from orders",
        target_tables=["orders"],
    )
    route_ev = route_plan(ctx, plan.model_dump())
    assert route_ev.actions.route == "sql_only"
    assert route_ev.actions.state_delta["last_executed_agent"] == "sql"

    # prepare_verification wraps execution trace
    ctx.state.update(route_ev.actions.state_delta)
    ver_ev = prepare_verification(ctx, "Total revenue is $1,234,567.")
    assert "Total revenue is $1,234,567." in ver_ev.output

    # verification_gate approves cleanly
    verdict = VerificationVerdict(
        approved=True,
        final_summary="Total revenue is **$1,234,567**.",
    )
    gate_ev = verification_gate(ctx, verdict.model_dump())
    assert gate_ev.actions.route == "done"
    assert gate_ev.actions.state_delta["retry_exhausted"] is False

    # finalize_response yields both UI content event and output event
    ctx.state.update(gate_ev.actions.state_delta)
    final_events = list(finalize_response(ctx, verdict.model_dump()))
    assert len(final_events) == 2
    assert final_events[0].content is not None
    assert final_events[1].output == "Total revenue is **$1,234,567**."


def test_workflow_sql_only_happy_path(monkeypatch, tmp_path: Path):
    db_path = tmp_path / "warehouse.duckdb"
    sandbox_dir = tmp_path / "sandbox"
    seed_all(db_path=db_path, sandbox_dir=sandbox_dir)
    monkeypatch.setenv("DATA_DB_PATH", str(db_path))
    monkeypatch.setenv("SANDBOX_DIR", str(sandbox_dir))
    monkeypatch.delenv("DATABASE_URL", raising=False)

    calls = []

    def stub_planner(node_input: str) -> dict:
        calls.append("planner")
        return AnalysisPlan(
            route="sql_only",
            reasoning="Direct SQL count",
            sql_task="Count orders",
            target_tables=["orders"],
        ).model_dump()

    def stub_de(node_input: str) -> str:
        calls.append("sql")
        return "SQL executed: SELECT COUNT(*) FROM orders -> 7954"

    def stub_prep(node_input: str) -> str:
        calls.append("prep")
        return "unexpected"

    def stub_stats(node_input: str) -> str:
        calls.append("stats")
        return "unexpected"

    def stub_verifier(node_input: str) -> dict:
        calls.append("verifier")
        return VerificationVerdict(
            approved=True,
            final_summary="There are 7,954 orders in the warehouse.",
        ).model_dump()

    wf = build_analysis_workflow(
        planner=stub_planner,
        data_engineer=stub_de,
        data_engineer_prep=stub_prep,
        stats=stub_stats,
        verifier=stub_verifier,
    )
    events, state = _run_workflow_with_message(wf, "How many orders?")

    assert calls == ["planner", "sql", "verifier"]
    assert state["retry_count"] == 0
    assert state["retry_exhausted"] is False
    outputs = [e.output for e in events if e.output is not None]
    assert outputs[-1] == "There are 7,954 orders in the warehouse."


def test_workflow_sql_then_modeling_with_one_retry(monkeypatch, tmp_path: Path):
    db_path = tmp_path / "warehouse.duckdb"
    sandbox_dir = tmp_path / "sandbox"
    seed_all(db_path=db_path, sandbox_dir=sandbox_dir)
    monkeypatch.setenv("DATA_DB_PATH", str(db_path))
    monkeypatch.setenv("SANDBOX_DIR", str(sandbox_dir))
    monkeypatch.delenv("DATABASE_URL", raising=False)

    calls = []
    verifier_calls = {"n": 0}

    def stub_planner(node_input: str) -> dict:
        calls.append("planner")
        return AnalysisPlan(
            route="sql_then_modeling",
            reasoning="Aggregate daily revenue then forecast",
            sql_task="Materialize daily revenue parquet",
            modeling_task="Forecast 14 days",
            target_tables=["orders"],
        ).model_dump()

    def stub_prep(node_input: str) -> str:
        calls.append("prep")
        return "Materialized daily_rev.parquet (365 rows)"

    def stub_stats(node_input: str) -> str:
        calls.append("stats")
        return f"Stats run received: {node_input}"

    def stub_verifier(node_input: str) -> dict:
        verifier_calls["n"] += 1
        calls.append(f"verifier_{verifier_calls['n']}")
        if verifier_calls["n"] == 1:
            return VerificationVerdict(
                approved=False,
                issues=["Missing 95% confidence intervals."],
                retry_target="modeling",
                retry_hint="Include 95% CI bounds and backtest MAPE.",
                final_summary="Draft missing CI.",
            ).model_dump()
        return VerificationVerdict(
            approved=True,
            final_summary="Verified 14-day forecast with 95% CI and MAPE.",
        ).model_dump()

    def stub_unused_de(node_input: str) -> str:
        return "unused"

    wf = build_analysis_workflow(
        planner=stub_planner,
        data_engineer=stub_unused_de,
        data_engineer_prep=stub_prep,
        stats=stub_stats,
        verifier=stub_verifier,
    )
    events, state = _run_workflow_with_message(wf, "Forecast revenue for 14 days")

    assert calls == ["planner", "prep", "stats", "verifier_1", "stats", "verifier_2"]
    assert state["retry_count"] == 1
    assert state["retry_exhausted"] is False
    outputs = [e.output for e in events if e.output is not None]
    assert outputs[-1] == "Verified 14-day forecast with 95% CI and MAPE."


def test_workflow_retry_cap_prevents_infinite_loop(monkeypatch, tmp_path: Path):
    db_path = tmp_path / "warehouse.duckdb"
    sandbox_dir = tmp_path / "sandbox"
    seed_all(db_path=db_path, sandbox_dir=sandbox_dir)
    monkeypatch.setenv("DATA_DB_PATH", str(db_path))
    monkeypatch.setenv("SANDBOX_DIR", str(sandbox_dir))
    monkeypatch.delenv("DATABASE_URL", raising=False)

    verifier_calls = {"n": 0}

    def stub_planner(node_input: str) -> dict:
        return AnalysisPlan(
            route="modeling_only",
            reasoning="Direct modeling",
            modeling_task="Run churn model",
            target_tables=["customers"],
        ).model_dump()

    def stub_stats(node_input: str) -> str:
        return "Bad output without held-out metrics."

    def always_reject(node_input: str) -> dict:
        verifier_calls["n"] += 1
        return VerificationVerdict(
            approved=False,
            issues=["Missing held-out ROC-AUC."],
            retry_target="modeling",
            retry_hint="Report held-out test metrics.",
            final_summary="Preliminary output (unverified).",
        ).model_dump()

    def stub_unused_de(node_input: str) -> str:
        return "unused"

    def stub_unused_prep(node_input: str) -> str:
        return "unused"

    wf = build_analysis_workflow(
        planner=stub_planner,
        data_engineer=stub_unused_de,
        data_engineer_prep=stub_unused_prep,
        stats=stub_stats,
        verifier=always_reject,
    )
    events, state = _run_workflow_with_message(wf, "Predict churn")

    assert verifier_calls["n"] == MAX_RETRIES + 1
    assert state["retry_count"] == MAX_RETRIES
    assert state["retry_exhausted"] is True
    final_output = [e.output for e in events if e.output is not None][-1]
    assert "Governance Note" in final_output
    assert "Missing held-out ROC-AUC." in final_output
