---
name: anomaly-root-cause
description: Anomaly detection and diagnostic investigation playbook pairing multivariate IsolationForest, Z-scores, dimensional slicing, and timeline plotting.
---

# Anomaly & Root-Cause Playbook

1. **Detect anomalies from multiple angles:**
   - Run `detect_anomalies_isolation_forest(filepath, metric_cols, contamination)` for joint/multivariate outlier detection.
   - Complement univariate spikes/drops with `calculate_z_scores(filepath, metric_col)` to report exact sigma deviations (`|z| > 3`).
2. **Generate visual artifact:** Call `plot_anomaly_timeline(filepath, date_col, metric_col, contamination)` so flagged dates stand out clearly on the full series.
3. **Investigate drivers responsibly:**
   - Highlight exact anomalous dates, metric values, and `anomaly_score` / `z_score` rankings (do not just report a count).
   - Suggest or inspect dimensional cuts (`channel`, `status`, `category`) to isolate where the spike or drop concentrated.
   - Avoid fabricating business causes (outages, promotions) unless supported directly by observed data or retrieved context documents.
4. **Report clearly:** Summarize anomaly count, `anomaly_rate_pct`, top flagged records, and the saved Plotly `artifact_filename`.
