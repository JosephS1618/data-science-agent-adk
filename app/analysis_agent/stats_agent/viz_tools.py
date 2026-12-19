"""Interactive Plotly visualization tools persisted as ADK Artifacts."""

from __future__ import annotations

import logging
import re

import pandas as pd
import plotly.graph_objects as go
from google.adk.agents.context import Context
from google.genai import types

from app.config import get_sandbox_dir

from .tools import (
    detect_anomalies_isolation_forest,
    forecast_time_series,
    generate_cohort_retention_matrix,
    load_parquet,
    predict_probability,
)

logger = logging.getLogger(__name__)

_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]+")
PLOTLY_MIME_TYPE = "application/vnd.plotly.v1+json"


def _safe_slug(name: str) -> str:
    return _SAFE_NAME_RE.sub("_", name.strip().lower()).strip("_-") or "metric"


async def _save_plotly_artifact(
    fig: go.Figure,
    filename: str,
    tool_context: Context,
) -> dict:
    """Persist a Plotly figure both in the ADK ArtifactService and under sandbox/artifacts."""
    json_str = fig.to_json()
    payload = json_str.encode("utf-8")

    artifacts_dir = get_sandbox_dir() / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    local_path = artifacts_dir / filename
    local_path.write_bytes(payload)

    version: int | None = None
    saved_in_session = False
    if tool_context is not None and hasattr(tool_context, "save_artifact"):
        part = types.Part(inline_data=types.Blob(mime_type=PLOTLY_MIME_TYPE, data=payload))
        try:
            version = await tool_context.save_artifact(filename=filename, artifact=part)
            saved_in_session = True
        except ValueError as exc:
            logger.debug("ArtifactService not configured for session; saved locally only: %s", exc)

    return {
        "status": "success",
        "artifact_filename": filename,
        "artifact_path": str(local_path),
        "artifact_version": version,
        "artifact_saved_in_session": saved_in_session,
        "mime_type": PLOTLY_MIME_TYPE,
    }


async def plot_forecast_chart(
    filepath: str,
    target_col: str,
    periods: int,
    tool_context: Context,
) -> dict:
    """Generates an interactive Plotly forecast chart with a 95% confidence band.

    Args:
        filepath: Warehouse table name or sandbox Parquet filename.
        target_col: Numeric time-series column to forecast.
        periods: Number of future steps to forecast.

    Returns:
        Dictionary with artifact metadata, model_selected, and backtest_metrics.
    """
    fc = forecast_time_series(filepath, target_col, periods)
    if "error" in fc:
        return fc

    df = load_parquet(filepath)
    date_col = "date" if "date" in df.columns else None
    if date_col is None:
        dt_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
        date_col = dt_cols[0] if dt_cols else None

    if date_col is not None:
        hist = df[[date_col, target_col]].copy()
        hist[date_col] = pd.to_datetime(hist[date_col], errors="coerce")
        hist[target_col] = pd.to_numeric(hist[target_col], errors="coerce")
        hist = hist.dropna().groupby(date_col, as_index=False)[target_col].sum().sort_values(date_col)
        hist_x = hist[date_col].dt.strftime("%Y-%m-%d").tolist()
        hist_y = hist[target_col].tolist()
    else:
        hist_y = pd.to_numeric(df[target_col], errors="coerce").dropna().tolist()
        hist_x = [f"t={i}" for i in range(len(hist_y))]

    fc_x = fc["forecast_dates"]
    fc_y = fc["forecast"]
    lower = [pair[0] for pair in fc["conf_int"]]
    upper = [pair[1] for pair in fc["conf_int"]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=hist_x, y=hist_y, mode="lines", name="Historical", line={"color": "#1f77b4"})
    )
    fig.add_trace(
        go.Scatter(
            x=fc_x,
            y=upper,
            mode="lines",
            line={"width": 0},
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fc_x,
            y=lower,
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor="rgba(255, 127, 14, 0.2)",
            name="95% Confidence Interval",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fc_x,
            y=fc_y,
            mode="lines",
            name=f"Forecast ({fc['model_selected']})",
            line={"color": "#ff7f0e", "dash": "dash"},
        )
    )
    fig.update_layout(
        title=f"{target_col} Forecast ({fc['model_selected']}, {periods} periods)",
        xaxis_title="Date",
        yaxis_title=target_col,
        template="plotly_white",
    )

    filename = f"forecast_{_safe_slug(target_col)}.plotly.json"
    meta = await _save_plotly_artifact(fig, filename, tool_context)
    return {
        **meta,
        "model_selected": fc["model_selected"],
        "backtest_metrics": fc["backtest_metrics"],
    }


async def plot_anomaly_timeline(
    filepath: str,
    date_col: str,
    metric_col: str,
    contamination: float,
    tool_context: Context,
) -> dict:
    """Generates an interactive Plotly timeline highlighting IsolationForest anomalies.

    Args:
        filepath: Warehouse table name or sandbox Parquet filename.
        date_col: Date or timestamp column for the x-axis.
        metric_col: Numeric metric column to monitor.
        contamination: Expected anomaly proportion in (0, 0.5].

    Returns:
        Dictionary with artifact metadata, anomaly_count, and anomaly_rate_pct.
    """
    anom = detect_anomalies_isolation_forest(filepath, [metric_col], contamination)
    if "error" in anom:
        return anom

    df = load_parquet(filepath)
    if date_col not in df.columns or metric_col not in df.columns:
        return {"error": f"Columns '{date_col}' or '{metric_col}' not found in '{filepath}'."}

    work = df[[date_col, metric_col]].copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work[metric_col] = pd.to_numeric(work[metric_col], errors="coerce")
    work = work.dropna().sort_values(date_col)
    work["date_str"] = work[date_col].dt.strftime("%Y-%m-%d")

    flagged_dates = {str(r.get(date_col, "")) for r in anom["anomalies"] if date_col in r}
    anom_points = work[work["date_str"].isin(flagged_dates)]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=work["date_str"].tolist(),
            y=work[metric_col].tolist(),
            mode="lines",
            name=metric_col,
            line={"color": "#2563eb"},
        )
    )
    if not anom_points.empty:
        fig.add_trace(
            go.Scatter(
                x=anom_points["date_str"].tolist(),
                y=anom_points[metric_col].tolist(),
                mode="markers",
                name="Flagged Anomalies",
                marker={"color": "#dc2626", "size": 9, "symbol": "diamond"},
            )
        )
    fig.update_layout(
        title=f"{metric_col} Anomaly Timeline ({anom['anomaly_count']} flagged)",
        xaxis_title=date_col,
        yaxis_title=metric_col,
        template="plotly_white",
    )

    filename = f"anomalies_{_safe_slug(metric_col)}.plotly.json"
    meta = await _save_plotly_artifact(fig, filename, tool_context)
    return {
        **meta,
        "anomaly_count": anom["anomaly_count"],
        "anomaly_rate_pct": anom["anomaly_rate_pct"],
    }


async def plot_cohort_heatmap(
    filepath: str,
    entity_col: str,
    acquisition_date_col: str,
    activity_date_col: str,
    tool_context: Context,
) -> dict:
    """Generates an interactive Plotly heatmap of monthly cohort retention percentages.

    Args:
        filepath: Warehouse table name or sandbox Parquet filename.
        entity_col: Unique entity identifier column (e.g., customer_id).
        acquisition_date_col: Acquisition/signup date column.
        activity_date_col: Activity/order date column.

    Returns:
        Dictionary with artifact metadata and cohort count.
    """
    cohort = generate_cohort_retention_matrix(
        filepath, entity_col, acquisition_date_col, activity_date_col
    )
    if "error" in cohort:
        return cohort

    pct_map: dict[str, dict[int, float]] = cohort["cohort_retention_pct"]
    cohorts = sorted(pct_map.keys())
    all_periods = sorted({p for row in pct_map.values() for p in row})

    z_matrix = []
    text_matrix = []
    for c in cohorts:
        row_vals = []
        row_txt = []
        for p in all_periods:
            val = pct_map[c].get(p)
            row_vals.append(val)
            row_txt.append(f"{val:.1f}%" if val is not None else "")
        z_matrix.append(row_vals)
        text_matrix.append(row_txt)

    fig = go.Figure(
        data=go.Heatmap(
            z=z_matrix,
            x=[f"M{p}" for p in all_periods],
            y=cohorts,
            text=text_matrix,
            texttemplate="%{text}",
            colorscale="Blues",
            colorbar={"title": "Retention %"},
            zmin=0,
            zmax=100,
        )
    )
    fig.update_layout(
        title=f"Monthly Cohort Retention Heatmap ({entity_col})",
        xaxis_title="Months Since Acquisition",
        yaxis_title="Cohort Month",
        template="plotly_white",
    )

    filename = "cohort_retention.plotly.json"
    meta = await _save_plotly_artifact(fig, filename, tool_context)
    return {**meta, "cohorts_plotted": len(cohorts)}


async def plot_feature_importance(
    filepath: str,
    target_event: str,
    tool_context: Context,
) -> dict:
    """Generates a horizontal Plotly bar chart of top held-out classifier feature importances.

    Args:
        filepath: Warehouse table name or sandbox Parquet filename.
        target_event: Discrete target column passed to `predict_probability`.

    Returns:
        Dictionary with artifact metadata, model_used, and held-out accuracy/ROC-AUC.
    """
    res = predict_probability(filepath, target_event)
    if "error" in res:
        return res

    top = list(reversed(res["top_feature_importances"]))
    features = [item["feature"] for item in top]
    importances = [item["importance"] for item in top]

    metric_label = (
        f"ROC-AUC: {res['roc_auc']:.3f}"
        if res.get("roc_auc") is not None
        else f"Accuracy: {res['accuracy']:.3f}"
    )

    fig = go.Figure(
        go.Bar(
            x=importances,
            y=features,
            orientation="h",
            marker={"color": "#0d9488"},
        )
    )
    fig.update_layout(
        title=(
            f"Top Feature Importances for '{target_event}' "
            f"({res['model_used']} — {metric_label})"
        ),
        xaxis_title="Importance",
        yaxis_title="Feature",
        template="plotly_white",
    )

    filename = f"feature_importance_{_safe_slug(target_event)}.plotly.json"
    meta = await _save_plotly_artifact(fig, filename, tool_context)
    return {
        **meta,
        "model_used": res["model_used"],
        "accuracy": res["accuracy"],
        "roc_auc": res.get("roc_auc"),
    }
