---
name: time-series-forecasting
description: Rigorous time-series forecasting playbook requiring daily grain verification, stationarity checks, holdout backtesting, confidence bounds, and forecast visualization.
---

# Time-Series Forecasting Playbook

1. **Confirm series grain & source:** Ensure the input table or materialized Parquet has a chronological date column and one aggregated numeric metric per period (e.g., daily `revenue`).
2. **Run backtested forecasting:** Call `forecast_time_series(filepath, target_col, periods)`. Never rely on a single unvalidated model order.
3. **Generate visual artifact:** Call `plot_forecast_chart(filepath, target_col, periods)` to save an interactive Plotly chart with the historical series, dashed forecast line, and shaded 95% confidence interval.
4. **Report statistical rigor:**
   - State `model_selected` and compare briefly with `candidates_evaluated`.
   - Report holdout backtest errors (`mae`, `rmse`, `mape_pct`, `holdout_size`).
   - Report ADF `stationarity` test result (`adf_statistic`, `p_value`, `is_stationary_0_05`).
   - Highlight the forecast range and 95% confidence interval bounds rather than dumping raw float lists.
   - Cite the saved Plotly `artifact_filename`.
