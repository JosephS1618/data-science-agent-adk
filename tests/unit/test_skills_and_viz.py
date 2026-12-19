import asyncio
import json
from pathlib import Path

import pytest
from google.adk.tools import FunctionTool
from google.adk.tools.skill_toolset import SkillToolset

from app.analysis_agent.data_engineer.agent import data_engineer_agent
from app.analysis_agent.skills_loader import build_skill_toolset, load_skills
from app.analysis_agent.stats_agent import viz_tools
from app.analysis_agent.stats_agent.agent import stats_agent
from scripts.seed_db import seed_all


class _FakeArtifactContext:
    def __init__(self) -> None:
        self.saved: dict[str, tuple[str, bytes]] = {}

    async def save_artifact(self, filename: str, artifact) -> int:
        blob = artifact.inline_data
        self.saved[filename] = (blob.mime_type, blob.data)
        return 0


@pytest.fixture
def seeded_env(monkeypatch, tmp_path: Path) -> tuple[Path, Path]:
    db_path = tmp_path / "warehouse.duckdb"
    sandbox_dir = tmp_path / "sandbox"
    seed_all(db_path=db_path, sandbox_dir=sandbox_dir)
    monkeypatch.setenv("DATA_DB_PATH", str(db_path))
    monkeypatch.setenv("SANDBOX_DIR", str(sandbox_dir))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    return db_path, sandbox_dir


def test_all_skills_load_and_attach_to_agents():
    skills = load_skills()
    names = {s.name for s in skills}
    assert names == {
        "sql-analytics",
        "time-series-forecasting",
        "classification-modeling",
        "anomaly-root-cause",
    }

    ts = build_skill_toolset(["sql-analytics"])
    assert isinstance(ts, SkillToolset)
    assert any(isinstance(t, SkillToolset) for t in data_engineer_agent.tools)
    assert any(isinstance(t, SkillToolset) for t in stats_agent.tools)


def test_all_plotly_chart_tools_and_artifacts(seeded_env):
    _, sandbox_dir = seeded_env
    # Clean legacy CSVs so forecast & anomaly charts can also run on clean_sample.parquet
    from app.analysis_agent.data_engineer.tools import clean_datasets

    assert clean_datasets()["status"] == "success"
    ctx = _FakeArtifactContext()

    async def _run_all():
        fc = await viz_tools.plot_forecast_chart("clean_sample.parquet", "revenue", 14, ctx)
        anom = await viz_tools.plot_anomaly_timeline(
            "clean_sample.parquet", "date", "revenue", 0.05, ctx
        )
        feat = await viz_tools.plot_feature_importance("customers", "churned", ctx)
        # Materialize customer orders for cohort heatmap
        from app.analysis_agent.data_engineer.tools import materialize_query_to_parquet

        mat = materialize_query_to_parquet(
            "SELECT o.customer_id, c.signup_date, o.order_date "
            "FROM orders o JOIN customers c ON o.customer_id = c.customer_id",
            "cohort_src.parquet",
        )
        assert mat["status"] == "success"
        cohort = await viz_tools.plot_cohort_heatmap(
            mat["filename"], "customer_id", "signup_date", "order_date", ctx
        )
        return fc, anom, feat, cohort

    results = asyncio.run(_run_all())
    for res in results:
        assert res["status"] == "success"
        assert res["artifact_saved_in_session"] is True
        assert res["artifact_version"] == 0
        local_file = Path(res["artifact_path"])
        assert local_file.exists()
        assert local_file.parent == sandbox_dir / "artifacts"
        parsed = json.loads(local_file.read_text(encoding="utf-8"))
        assert "data" in parsed
        assert "layout" in parsed
        assert res["artifact_filename"] in ctx.saved


def test_viz_tool_declarations_omit_tool_context():
    for fn in (
        viz_tools.plot_forecast_chart,
        viz_tools.plot_anomaly_timeline,
        viz_tools.plot_cohort_heatmap,
        viz_tools.plot_feature_importance,
    ):
        decl = FunctionTool(func=fn)._get_declaration()
        assert decl is not None
        assert decl.name == fn.__name__
        schema = decl.parameters_json_schema or {}
        assert "tool_context" not in schema.get("properties", {})
