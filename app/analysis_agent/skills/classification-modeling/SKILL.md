---
name: classification-modeling
description: Leak-free classification playbook emphasizing stratified train/test splits, held-out metrics, feature drivers, and feature-importance visualization.
---

# Classification Modeling Playbook

1. **Confirm target validity:** Verify the target column is discrete/binary or low-cardinality multiclass (e.g., `churned` in `customers`).
2. **Train & evaluate without leakage:** Call `predict_probability(filepath, target_event)`. The tool excludes ID/PII columns, performs a stratified 80/20 split, and evaluates strictly on the held-out test set.
3. **Generate visual artifact:** Call `plot_feature_importance(filepath, target_event)` to save a horizontal bar chart annotated with `model_used` and held-out ROC-AUC / accuracy.
4. **Report metrics honestly:**
   - Always state `model_used`, `train_rows`, `test_rows`, and `features_used`.
   - For binary tasks, report held-out `roc_auc`, `f1_score`, `precision`, `recall`, `accuracy`, `confusion_matrix`, and held-out probability summary.
   - For multiclass tasks, report `accuracy`, `f1_macro`, and `roc_auc_ovr` (when defined).
   - List the top feature drivers from `top_feature_importances`, noting they indicate predictive importance rather than causality.
   - Cite the saved Plotly `artifact_filename`.
