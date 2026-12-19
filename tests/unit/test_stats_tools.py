from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from google.adk.tools import FunctionTool

from app.analysis_agent.data_engineer import tools as de_tools
from app.analysis_agent.stats_agent import tools as st_tools


@pytest.fixture
def sandbox(monkeypatch, tmp_path: Path) -> Path:
    sandbox_dir = tmp_path / "sandbox"
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SANDBOX_DIR", str(sandbox_dir))
    return sandbox_dir


def _write_parquet(sandbox: Path, name: str, df: pd.DataFrame) -> str:
    path = sandbox / name
    df.to_parquet(path, index=False)
    return name


def test_forecast_time_series_seasonal_backtest(sandbox: Path):
    rng = np.random.default_rng(7)
    n = 90
    dates = pd.date_range("2025-01-01", periods=n, freq="D")
    seasonal = np.array([0, 40, 80, 110, 160, -100, -140])[dates.dayofweek.to_numpy()]
    values = 1000.0 + 3.0 * np.arange(n) + seasonal + rng.normal(0, 15, size=n)
    fname = _write_parquet(sandbox, "ts.parquet", pd.DataFrame({"date": dates, "revenue": values}))

    res = st_tools.forecast_time_series(fname, "revenue", periods=14)
    assert "error" not in res
    assert len(res["forecast"]) == 14
    assert len(res["forecast_dates"]) == 14
    assert len(res["conf_int"]) == 14
    assert res["backtest_metrics"]["holdout_size"] >= 7
    assert res["backtest_metrics"]["mae"] >= 0
    assert np.std(res["forecast"]) > 10.0  # Does not flatline on seasonal data
    assert res["stationarity"]["tested"] is True

    missing = st_tools.forecast_time_series(fname, "does_not_exist", periods=7)
    assert "error" in missing


def test_predict_probability_binary_categorical_and_multiclass(sandbox: Path):
    rng = np.random.default_rng(42)
    n = 400
    tickets = rng.poisson(2.5, size=n)
    spend = rng.normal(300, 80, size=n)
    segment = rng.choice(["Consumer", "SMB", "Enterprise"], size=n)
    seg_w = np.where(segment == "Consumer", 0.9, np.where(segment == "SMB", 0.0, -1.1))
    logit = -1.2 + 1.1 * (tickets - 2.5) - 0.015 * (spend - 300) + seg_w
    churn = (rng.random(n) < (1.0 / (1.0 + np.exp(-logit)))).astype(int)
    df_bin = pd.DataFrame(
        {
            "customer_id": [f"C{i}" for i in range(n)],
            "email": [f"u{i}@example.com" for i in range(n)],
            "support_tickets": tickets,
            "monthly_spend": spend,
            "segment": segment,
            "churned": churn,
        }
    )
    bin_file = _write_parquet(sandbox, "churn.parquet", df_bin)

    res = st_tools.predict_probability(bin_file, "churned")
    assert "error" not in res
    assert res["task_type"] == "binary"
    assert res["train_rows"] + res["test_rows"] == n
    assert "customer_id" not in res["features_used"]
    assert "email" not in res["features_used"]
    assert res["roc_auc"] > 0.75
    assert len(res["top_feature_importances"]) > 0

    # Multiclass target
    df_multi = df_bin.copy()
    df_multi["tier"] = rng.choice(["Low", "Mid", "High"], size=n)
    multi_file = _write_parquet(sandbox, "multi.parquet", df_multi)
    multi_res = st_tools.predict_probability(multi_file, "tier")
    assert "error" not in multi_res
    assert multi_res["task_type"] == "multiclass"
    assert "f1_macro" in multi_res

    # Single-class error
    df_single = df_bin.copy()
    df_single["churned"] = 0
    single_file = _write_parquet(sandbox, "single.parquet", df_single)
    assert "error" in st_tools.predict_probability(single_file, "churned")


def test_cluster_entities_scales_features(sandbox: Path):
    rng = np.random.default_rng(1)
    # Cluster separation lives on tiny-scale col_a; col_b is pure huge-scale noise
    n_half = 40
    col_a = np.concatenate([rng.normal(0.0, 0.05, n_half), rng.normal(1.0, 0.05, n_half)])
    col_b = rng.normal(1_000_000.0, 100.0, 2 * n_half)
    fname = _write_parquet(sandbox, "clust.parquet", pd.DataFrame({"a": col_a, "b": col_b}))

    res = st_tools.cluster_entities(fname, ["a", "b"], k_clusters=2)
    assert "error" not in res
    assert res["scaled"] is True
    assert sum(res["cluster_sizes"]) == 2 * n_half
    assert res["silhouette_score"] > 0.4


def test_calculate_rfm_scores(sandbox: Path):
    rows = []
    base = pd.Timestamp("2025-01-01")
    for cid in range(1, 21):
        for k in range(cid % 4 + 1):
            rows.append(
                {
                    "customer_id": f"C{cid}",
                    "order_date": base + pd.Timedelta(days=cid * 5 + k * 2),
                    "revenue": 50.0 * (cid % 5 + 1),
                }
            )
    fname = _write_parquet(sandbox, "rfm.parquet", pd.DataFrame(rows))

    res = st_tools.calculate_rfm_scores(fname, "customer_id", "order_date", "revenue")
    assert "error" not in res
    assert res["total_customers"] == 20
    assert sum(res["segments"].values()) == 20
    assert "Monetary" in res["summary"]


def test_detect_anomalies_isolation_forest_multivariate(sandbox: Path):
    rng = np.random.default_rng(9)
    n = 100
    dates = pd.date_range("2025-01-01", periods=n, freq="D")
    rev = rng.normal(1000, 30, size=n)
    orders = rng.normal(50, 3, size=n)
    rev[10] = 250.0
    orders[10] = 10.0
    rev[75] = 2600.0
    orders[75] = 130.0
    fname = _write_parquet(
        sandbox, "iso.parquet", pd.DataFrame({"date": dates, "revenue": rev, "orders": orders})
    )

    res = st_tools.detect_anomalies_isolation_forest(fname, ["revenue", "orders"], contamination=0.05)
    assert "error" not in res
    assert res["anomaly_count"] >= 2
    flagged_dates = {row["date"] for row in res["anomalies"]}
    assert "2025-01-11" in flagged_dates
    assert "2025-03-17" in flagged_dates


def test_calculate_z_scores_outlier_and_zero_variance(sandbox: Path):
    dates = pd.date_range("2025-01-01", periods=50, freq="D")
    vals = np.full(50, 100.0)
    vals[25] = 500.0
    fname = _write_parquet(sandbox, "z.parquet", pd.DataFrame({"date": dates, "metric": vals}))

    res = st_tools.calculate_z_scores(fname, "metric")
    assert "error" not in res
    assert res["outlier_count_gt_3_std"] == 1
    assert res["outliers"][0]["date"] == "2025-01-26"

    const_file = _write_parquet(sandbox, "const.parquet", pd.DataFrame({"metric": [5.0] * 10}))
    const_res = st_tools.calculate_z_scores(const_file, "metric")
    assert const_res["outlier_count_gt_3_std"] == 0
    assert "zero variance" in const_res["note"].lower()


def test_nlp_tools_and_empty_safety(sandbox: Path):
    texts = [
        "fast shipping delivery arrived on time",
        "shipping delay courier tracking updates",
        "checkout payment failed gateway error",
        "smooth checkout payment experience discount",
        "great build quality durable design",
        "solid quality performance battery life",
    ]
    fname = _write_parquet(sandbox, "txt.parquet", pd.DataFrame({"review": texts}))

    topics = st_tools.extract_topics(fname, "review", n_topics=3)
    assert "error" not in topics
    assert len(topics["topics"]) == 3

    ngrams = st_tools.get_top_ngrams(fname, "review", n=2)
    assert "error" not in ngrams
    assert len(ngrams["top_ngrams"]) > 0

    empty_file = _write_parquet(sandbox, "empty.parquet", pd.DataFrame({"review": ["", "   ", None]}))
    assert "error" in st_tools.extract_topics(empty_file, "review")
    assert "error" in st_tools.get_top_ngrams(empty_file, "review", n=2)


def test_correlation_matrix_and_multi_predictor_regression(sandbox: Path):
    rng = np.random.default_rng(123)
    n = 120
    x1 = rng.normal(10, 2, size=n)
    x2 = rng.normal(5, 1.5, size=n)
    noise = rng.normal(0, 0.5, size=n)
    y = 3.0 + 2.5 * x1 - 1.2 * x2 + noise
    indep = rng.normal(0, 1, size=n)
    fname = _write_parquet(
        sandbox, "reg.parquet", pd.DataFrame({"x1": x1, "x2": x2, "y": y, "indep": indep})
    )

    corr = st_tools.calculate_correlation_matrix(fname, ["x1", "y", "indep"])
    assert "error" not in corr
    pair_x1_y = next(p for p in corr["pairwise"] if {p["col_a"], p["col_b"]} == {"x1", "y"})
    assert pair_x1_y["pearson_r"] > 0.7
    assert pair_x1_y["spearman_rho"] > 0.7
    assert pair_x1_y["significant_at_0_05"] is True

    reg = st_tools.run_linear_regression(fname, ["x1", "x2"], "y")
    assert "error" not in reg
    assert reg["n_observations"] == n
    assert reg["adj_r_squared"] > 0.95
    assert abs(reg["coefficients"]["x1"] - 2.5) < 0.2
    assert abs(reg["coefficients"]["x2"] - (-1.2)) < 0.2
    assert "conf_int_95" in reg
    assert "causation" in reg["statistical_note"].lower()


def test_cohort_retention_matrix_custom_entity_col(sandbox: Path):
    df = pd.DataFrame(
        {
            "acct_id": ["A1", "A1", "A1", "A2", "A2", "A3", "A3"],
            "signup": [
                "2025-01-05", "2025-01-05", "2025-01-05",
                "2025-01-12", "2025-01-12",
                "2025-02-01", "2025-02-01",
            ],
            "activity": [
                "2025-01-10", "2025-02-10", "2025-03-10",
                "2025-01-15", "2024-12-20",  # negative offset should be dropped
                "2025-02-02", "2025-03-02",
            ],
        }
    )
    fname = _write_parquet(sandbox, "cohort.parquet", df)

    res = st_tools.generate_cohort_retention_matrix(fname, "acct_id", "signup", "activity")
    assert "error" not in res
    assert res["entity_col"] == "acct_id"
    assert res["dropped_negative_offset_rows"] == 1
    assert res["cohort_retention_pct"]["2025-01"][0] == 100.0
    assert res["cohort_retention_pct"]["2025-01"][1] == 50.0
    assert res["cohort_retention_pct"]["2025-02"][0] == 100.0
    assert res["cohort_retention_pct"]["2025-02"][1] == 100.0


def test_all_adk_tool_declarations_and_root_agent_import():
    from google.adk.workflow import Workflow

    from app.analysis_agent.agent import root_agent
    from app.analysis_agent.data_engineer.agent import data_engineer_agent
    from app.analysis_agent.stats_agent import viz_tools

    assert isinstance(root_agent, Workflow)
    assert data_engineer_agent.before_tool_callback is not None
    all_tools = [
        de_tools.list_tables,
        de_tools.describe_table,
        de_tools.profile_column,
        de_tools.clean_datasets,
        de_tools.execute_sql_query,
        de_tools.materialize_query_to_parquet,
        de_tools.ingest_csv_to_table,
        st_tools.forecast_time_series,
        st_tools.predict_probability,
        st_tools.cluster_entities,
        st_tools.calculate_rfm_scores,
        st_tools.detect_anomalies_isolation_forest,
        st_tools.calculate_z_scores,
        st_tools.extract_topics,
        st_tools.get_top_ngrams,
        st_tools.calculate_correlation_matrix,
        st_tools.run_linear_regression,
        st_tools.generate_cohort_retention_matrix,
        viz_tools.plot_forecast_chart,
        viz_tools.plot_anomaly_timeline,
        viz_tools.plot_cohort_heatmap,
        viz_tools.plot_feature_importance,
    ]
    for fn in all_tools:
        tool = FunctionTool(func=fn)
        decl = tool._get_declaration()
        assert decl is not None
        assert decl.name == fn.__name__
