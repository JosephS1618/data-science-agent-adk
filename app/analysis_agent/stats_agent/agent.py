"""Statistical & Visualization LlmAgent with progressive-disclosure SkillToolset."""

from __future__ import annotations

import os

from google.adk.agents import LlmAgent

from app.analysis_agent.skills_loader import build_skill_toolset

from .tools import (
    calculate_correlation_matrix,
    calculate_rfm_scores,
    calculate_z_scores,
    cluster_entities,
    detect_anomalies_isolation_forest,
    extract_topics,
    forecast_time_series,
    generate_cohort_retention_matrix,
    get_top_ngrams,
    predict_probability,
    run_linear_regression,
)
from .viz_tools import (
    plot_anomaly_timeline,
    plot_cohort_heatmap,
    plot_feature_importance,
    plot_forecast_chart,
)

MODEL = os.getenv("ADK_MODEL", "gemini-2.0-flash")

stats_agent_instruction = """
You are the Statistical & Visualization specialist in an ADK 2.0 analytical workflow.

**User Request:** {user_query}
**Warehouse Tables:** {warehouse_schema}
**Assigned Modeling Task:** {modeling_task}
**Verifier Retry Feedback (if any):** {retry_feedback}

**Data Inputs:**
Your tools accept EITHER a live warehouse table name (e.g., `orders`, `customers`, `marketing_spend`)
OR a sandbox `.parquet` filename produced by `data_engineer_prep_agent` or `clean_datasets`.

**Progressive Skills:**
Consult your loaded skills (`time-series-forecasting`, `classification-modeling`,
`anomaly-root-cause`) for methodology checklists and required metrics before answering.

**Visualization:**
Generate the matching Plotly chart artifact whenever applicable:
- Forecasting → `plot_forecast_chart`
- Anomaly detection → `plot_anomaly_timeline`
- Classification → `plot_feature_importance`
- Cohort retention → `plot_cohort_heatmap`

**Rigor Rules:**
- NEVER invent column names, filenames, or metrics.
- Report exact tool outputs: holdout backtest errors (MAE/RMSE/MAPE), held-out ML metrics
  (ROC-AUC, F1, `model_used`), confidence intervals, p-values, sample sizes, and any saved
  Plotly `artifact_filename`.
- Explicitly note that correlation/regression reflect association, not causation.
"""

stats_agent = LlmAgent(
    model=MODEL,
    name="stats_agent",
    description=(
        "Runs backtested forecasting, leak-free classification, scaled clustering, RFM, "
        "multivariate anomaly detection, NLP, correlation, multi-predictor regression, "
        "cohort retention, and saves interactive Plotly chart artifacts."
    ),
    instruction=stats_agent_instruction,
    tools=[
        forecast_time_series,
        predict_probability,
        cluster_entities,
        calculate_rfm_scores,
        detect_anomalies_isolation_forest,
        calculate_z_scores,
        extract_topics,
        get_top_ngrams,
        calculate_correlation_matrix,
        run_linear_regression,
        generate_cohort_retention_matrix,
        plot_forecast_chart,
        plot_anomaly_timeline,
        plot_cohort_heatmap,
        plot_feature_importance,
        build_skill_toolset(
            [
                "time-series-forecasting",
                "classification-modeling",
                "anomaly-root-cause",
            ]
        ),
    ],
)
