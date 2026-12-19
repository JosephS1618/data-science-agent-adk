import logging
import os
import re
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import pearsonr, spearmanr, zscore
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.stattools import adfuller

from app.config import get_sandbox_dir
from app.db import get_connector

logger = logging.getLogger(__name__)

_ID_PII_PATTERN = re.compile(
    r"(^id$|_id$|\bid\b|^index$|email|phone|website|url|first_?name|last_?name|^name$|review_text)",
    re.IGNORECASE,
)


def load_parquet(filepath: str) -> pd.DataFrame:
    """Load a dataset from a sandbox Parquet file or directly from a live warehouse table."""
    sandbox_dir = get_sandbox_dir()
    basename = os.path.basename(filepath)

    # 1. Exact sandbox Parquet match (or .csv -> clean_*.parquet auto-correction)
    candidate_name = basename
    if candidate_name.endswith(".csv"):
        candidate_name = candidate_name.replace(".csv", ".parquet")
        if not candidate_name.startswith("clean_"):
            candidate_name = "clean_" + candidate_name

    actual_path = sandbox_dir / candidate_name
    if actual_path.exists():
        try:
            return pd.read_parquet(actual_path)
        except Exception as e:
            raise ValueError(
                f"Failed to read {candidate_name} as parquet. Is it a valid Parquet file? Error: {e}"
            ) from e

    # 2. Direct live warehouse table read (e.g. "orders", "customers", "marketing_spend")
    table_candidate = basename.removesuffix(".parquet").strip().lower()
    available_tables: list[str] = []
    try:
        connector = get_connector()
        schema_map = connector.get_schema_map()
        available_tables = sorted(schema_map)
        if table_candidate in schema_map:
            quoted = '"' + table_candidate.replace('"', '""') + '"'
            return connector.query_dataframe(f"SELECT * FROM {quoted}")
    except FileNotFoundError:
        pass

    sandbox_files = sorted(p.name for p in sandbox_dir.glob("*.parquet"))
    raise FileNotFoundError(
        f"Dataset '{filepath}' not found as a sandbox Parquet file or warehouse table. "
        f"Available warehouse tables: {available_tables}. "
        f"Available sandbox Parquet files: {sandbox_files}."
    )


def _detect_date_col(df: pd.DataFrame) -> str | None:
    if "date" in df.columns:
        return "date"
    dt_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    if dt_cols:
        return dt_cols[0]
    for col in df.columns:
        if "date" in col.lower() or "time" in col.lower():
            return col
    return None


def _compute_forecast_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    non_zero = np.abs(y_true) > 1e-9
    mape_pct = (
        float(np.mean(np.abs((y_true[non_zero] - y_pred[non_zero]) / y_true[non_zero])) * 100.0)
        if np.any(non_zero)
        else None
    )
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape_pct": round(mape_pct, 4) if mape_pct is not None else None,
    }


def _to_json_scalar(val: object) -> object:
    if pd.isna(val):
        return None
    if isinstance(val, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(val).strftime("%Y-%m-%d")
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.floating):
        return round(float(val), 6) if np.isfinite(val) else None
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, float):
        return round(val, 6) if np.isfinite(val) else None
    return val


def forecast_time_series(filepath: str, target_col: str, periods: int) -> dict:
    """Forecasts a numeric time series using backtested ARIMA / Holt-Winters model selection.

    Args:
        filepath: Parquet filename in the sandbox directory.
        target_col: Numeric metric column to forecast.
        periods: Number of future steps to forecast (must be >= 1).

    Returns:
        Dictionary with forecast values, dates, 95% confidence intervals, selected model,
        holdout backtest metrics (MAE, RMSE, MAPE), and ADF stationarity test results.
    """
    if periods < 1:
        return {"error": "periods must be at least 1."}

    df = load_parquet(filepath)
    if target_col not in df.columns:
        return {"error": f"Column '{target_col}' not found. Available columns: {df.columns.tolist()}"}

    date_col = _detect_date_col(df)
    work = df.copy()
    work[target_col] = pd.to_numeric(work[target_col], errors="coerce")

    inferred_freq: str | None = None
    if date_col is not None:
        work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
        work = work.dropna(subset=[date_col, target_col]).sort_values(date_col)
        series = work.groupby(date_col)[target_col].sum().sort_index()
        if len(series) >= 3:
            inferred = pd.infer_freq(series.index)
            if inferred:
                inferred_freq = inferred
                series = series.asfreq(inferred)
                if series.isna().any():
                    series = series.interpolate(method="linear").bfill().ffill()
    else:
        series = work[target_col].dropna().reset_index(drop=True)

    if len(series) < 10:
        return {"error": f"Need at least 10 valid numeric points to forecast; found {len(series)}."}

    # Stationarity check via Augmented Dickey-Fuller test
    stationarity: dict = {"tested": False}
    if float(series.std()) > 0:
        try:
            adf_stat, adf_pvalue, *_ = adfuller(series.to_numpy(dtype=float))
            stationarity = {
                "tested": True,
                "adf_statistic": round(float(adf_stat), 4),
                "p_value": round(float(adf_pvalue), 6),
                "is_stationary_0_05": bool(adf_pvalue < 0.05),
            }
        except Exception as e:  # noqa: BLE001 - non-fatal diagnostic test
            stationarity = {"tested": False, "reason": str(e)}
    else:
        stationarity = {"tested": False, "reason": "Series is constant (zero variance)."}

    holdout_size = min(max(7, len(series) // 5), max(1, len(series) // 3))
    train = series.iloc[:-holdout_size]
    test = series.iloc[-holdout_size:]
    y_test = test.to_numpy(dtype=float)

    candidates: list[tuple[str, dict, tuple[str, object]]] = []
    arima_orders = [(1, 1, 1), (1, 1, 0), (0, 1, 1), (2, 1, 1)]
    best_arima: tuple[float, tuple[int, int, int]] | None = None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for order in arima_orders:
            try:
                fit = ARIMA(train.to_numpy(dtype=float), order=order).fit()
                if best_arima is None or fit.aic < best_arima[0]:
                    best_arima = (float(fit.aic), order)
            except Exception as exc:  # noqa: BLE001 - skip non-converging ARIMA candidate
                logger.debug("ARIMA%s failed during grid search: %s", order, exc)
                continue

        if best_arima is not None:
            order = best_arima[1]
            try:
                fit = ARIMA(train.to_numpy(dtype=float), order=order).fit()
                preds = np.asarray(fit.forecast(steps=holdout_size), dtype=float)
                metrics = _compute_forecast_metrics(y_test, preds)
                candidates.append((f"ARIMA{order}", metrics, ("arima", order)))
            except Exception as exc:  # noqa: BLE001 - skip failed holdout evaluation
                logger.debug("ARIMA%s holdout forecast failed: %s", order, exc)

        if len(train) >= 21:
            try:
                hw_fit = ExponentialSmoothing(
                    train.to_numpy(dtype=float),
                    trend="add",
                    seasonal="add",
                    seasonal_periods=7,
                    initialization_method="estimated",
                ).fit(optimized=True)
                preds = np.asarray(hw_fit.forecast(holdout_size), dtype=float)
                metrics = _compute_forecast_metrics(y_test, preds)
                candidates.append(("HoltWinters(add,add,7)", metrics, ("hw", 7)))
            except Exception as exc:  # noqa: BLE001 - skip if Holt-Winters fails to converge
                logger.debug("Holt-Winters holdout forecast failed: %s", exc)

        if not candidates:
            # Final fallback: ARIMA(1, 1, 0)
            fallback_order = (1, 1, 0)
            fit = ARIMA(train.to_numpy(dtype=float), order=fallback_order).fit()
            preds = np.asarray(fit.forecast(steps=holdout_size), dtype=float)
            metrics = _compute_forecast_metrics(y_test, preds)
            candidates.append((f"ARIMA{fallback_order}", metrics, ("arima", fallback_order)))

        def _score_key(item: tuple[str, dict, tuple[str, object]]) -> float:
            m = item[1]
            return m["mape_pct"] if m["mape_pct"] is not None else m["mae"]

        best_name, best_metrics, (model_kind, model_param) = min(candidates, key=_score_key)
        best_metrics["holdout_size"] = int(holdout_size)

        # Refit winning model on full series
        full_values = series.to_numpy(dtype=float)
        if model_kind == "hw":
            full_fit = ExponentialSmoothing(
                full_values,
                trend="add",
                seasonal="add",
                seasonal_periods=int(model_param),
                initialization_method="estimated",
            ).fit(optimized=True)
            mean_fc = np.asarray(full_fit.forecast(periods), dtype=float)
            resid_std = float(np.std(full_fit.resid, ddof=1)) if len(full_fit.resid) > 2 else 0.0
            horizons = np.sqrt(np.arange(1, periods + 1, dtype=float))
            margin = 1.96 * resid_std * horizons
            conf_int = np.column_stack([mean_fc - margin, mean_fc + margin])
        else:
            full_fit = ARIMA(full_values, order=model_param).fit()
            fc_res = full_fit.get_forecast(steps=periods)
            mean_fc = np.asarray(fc_res.predicted_mean, dtype=float)
            conf_int = np.asarray(fc_res.conf_int(), dtype=float)

    if isinstance(series.index, pd.DatetimeIndex):
        freq = inferred_freq or "D"
        future_idx = pd.date_range(
            start=series.index[-1] + pd.tseries.frequencies.to_offset(freq),
            periods=periods,
            freq=freq,
        )
        forecast_dates = [d.strftime("%Y-%m-%d") for d in future_idx]
    else:
        start_step = len(series)
        forecast_dates = [f"t+{i}" for i in range(1, periods + 1)]
        _ = start_step

    return {
        "forecast": [round(float(v), 2) for v in mean_fc],
        "forecast_dates": forecast_dates,
        "conf_int": [[round(float(lo), 2), round(float(hi), 2)] for lo, hi in conf_int],
        "periods": int(periods),
        "target_col": target_col,
        "model_selected": best_name,
        "backtest_metrics": best_metrics,
        "candidates_evaluated": [
            {"model": name, **metrics} for name, metrics, _ in candidates
        ],
        "stationarity": stationarity,
    }


def _build_classifier(n_classes: int) -> tuple[object, str]:
    """Return XGBClassifier when OpenMP/xgboost loads cleanly, else sklearn GradientBoosting."""
    try:
        import xgboost as xgb

        if n_classes == 2:
            return xgb.XGBClassifier(eval_metric="logloss", random_state=42), "XGBClassifier"
        return (
            xgb.XGBClassifier(
                objective="multi:softprob",
                num_class=n_classes,
                eval_metric="mlogloss",
                random_state=42,
            ),
            "XGBClassifier",
        )
    except Exception as exc:  # noqa: BLE001 - catch missing libomp / XGBoostError on macOS
        logger.debug("xgboost unavailable (%s); falling back to GradientBoostingClassifier", exc)
        return GradientBoostingClassifier(random_state=42), "GradientBoostingClassifier"


def predict_probability(filepath: str, target_event: str) -> dict:
    """Trains XGBoost on a stratified train/test split and reports held-out metrics.

    Args:
        filepath: Parquet filename in the sandbox directory.
        target_event: Categorical or binary target column to predict.

    Returns:
        Dictionary with held-out classification metrics, probability summary,
        top feature importances, and split metadata.
    """
    df = load_parquet(filepath)
    if target_event not in df.columns:
        return {
            "error": f"Target column '{target_event}' not found. "
            f"Available columns: {df.columns.tolist()}"
        }

    work = df.dropna(subset=[target_event]).copy()
    if len(work) < 20:
        return {"error": f"Need at least 20 labeled rows for train/test split; found {len(work)}."}

    le = LabelEncoder()
    y = le.fit_transform(work[target_event].astype(str))
    classes = [str(c) for c in le.classes_]
    n_classes = len(classes)
    if n_classes < 2:
        return {
            "error": f"Target column '{target_event}' must have at least 2 classes; found {n_classes}."
        }

    numeric_features: list[str] = []
    categorical_features: list[str] = []

    for col in work.columns:
        if col == target_event:
            continue
        if _ID_PII_PATTERN.search(col):
            continue
        series = work[col]
        if pd.api.types.is_datetime64_any_dtype(series):
            continue
        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            numeric_features.append(col)
        elif series.nunique(dropna=True) <= 20:
            categorical_features.append(col)

    features_used = numeric_features + categorical_features
    if not features_used:
        return {"error": "No usable non-ID numeric or low-cardinality categorical features found."}

    X = work[features_used].copy()
    for col in numeric_features:
        if pd.api.types.is_bool_dtype(X[col]):
            X[col] = X[col].astype(int)

    min_class_count = int(np.bincount(y).min())
    stratify_y = y if min_class_count >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify_y
    )

    transformers = []
    if numeric_features:
        transformers.append(
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric_features)
        )
    if categorical_features:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_features,
            )
        )

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    classifier, model_name = _build_classifier(n_classes)

    pipeline = Pipeline([("preprocess", preprocessor), ("model", classifier)])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)

    # Extract top 10 feature importances mapped back to transformed feature names
    raw_names = pipeline.named_steps["preprocess"].get_feature_names_out()
    clean_names = [re.sub(r"^(num|cat)__", "", name) for name in raw_names]
    importances = pipeline.named_steps["model"].feature_importances_
    top_indices = np.argsort(importances)[::-1][:10]
    top_features = [
        {"feature": str(clean_names[i]), "importance": round(float(importances[i]), 6)}
        for i in top_indices
    ]

    result: dict = {
        "target_event": target_event,
        "model_used": model_name,
        "task_type": "binary" if n_classes == 2 else "multiclass",
        "class_labels": classes,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "features_used": features_used,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "top_feature_importances": top_features,
    }

    if n_classes == 2:
        pos_probs = y_proba[:, 1]
        roc_auc = (
            round(float(roc_auc_score(y_test, pos_probs)), 4)
            if len(np.unique(y_test)) == 2
            else None
        )
        result.update(
            {
                "roc_auc": roc_auc,
                "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
                "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
                "average_probability": round(float(np.mean(pos_probs)), 4),
                "max_probability": round(float(np.max(pos_probs)), 4),
                "min_probability": round(float(np.min(pos_probs)), 4),
            }
        )
    else:
        roc_auc_ovr = None
        if len(np.unique(y_test)) == n_classes:
            try:
                roc_auc_ovr = round(
                    float(roc_auc_score(y_test, y_proba, multi_class="ovr")), 4
                )
            except ValueError as exc:
                logger.debug("Multiclass ROC-AUC unavailable: %s", exc)
                roc_auc_ovr = None
        result.update(
            {
                "f1_macro": round(
                    float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4
                ),
                "roc_auc_ovr": roc_auc_ovr,
            }
        )

    return result


def cluster_entities(filepath: str, feature_cols: list[str], k_clusters: int) -> dict:
    """Standardizes numeric features and clusters entities with KMeans + Silhouette score.

    Args:
        filepath: Parquet filename in the sandbox directory.
        feature_cols: Non-empty list of numeric columns used for clustering.
        k_clusters: Number of clusters (must satisfy 2 <= k_clusters < row count).

    Returns:
        Dictionary with cluster sizes, original-scale centers, silhouette score, and inertia.
    """
    if not feature_cols:
        return {"error": "feature_cols must contain at least one numeric column."}

    df = load_parquet(filepath)
    missing_cols = [c for c in feature_cols if c not in df.columns]
    if missing_cols:
        return {"error": f"Missing columns: {missing_cols}"}

    non_numeric = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        return {"error": f"Clustering requires numeric columns; non-numeric: {non_numeric}"}

    if k_clusters < 2 or k_clusters >= len(df):
        return {
            "error": f"k_clusters must satisfy 2 <= k_clusters < {len(df)}; got {k_clusters}."
        }

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_raw = df[feature_cols].to_numpy(dtype=float)
    X_imputed = imputer.fit_transform(X_raw)
    X_scaled = scaler.fit_transform(X_imputed)

    kmeans = KMeans(n_clusters=k_clusters, n_init="auto", random_state=42)
    labels = kmeans.fit_predict(X_scaled)

    counts = np.bincount(labels, minlength=k_clusters)
    centers_original = scaler.inverse_transform(kmeans.cluster_centers_)
    unique_labels = len(np.unique(labels))
    sil_score = (
        round(float(silhouette_score(X_scaled, labels)), 4)
        if 1 < unique_labels < len(df)
        else None
    )

    total_rows = len(df)
    clusters = []
    for cid in range(k_clusters):
        center_map = {
            col: round(float(centers_original[cid, idx]), 4)
            for idx, col in enumerate(feature_cols)
        }
        clusters.append(
            {
                "cluster_id": cid,
                "size": int(counts[cid]),
                "pct_of_total": round(float(counts[cid] / total_rows * 100.0), 2),
                "center": center_map,
            }
        )

    return {
        "cluster_sizes": [int(c) for c in counts],
        "cluster_centers": [[round(float(v), 4) for v in row] for row in centers_original],
        "clusters": clusters,
        "silhouette_score": sil_score,
        "inertia": round(float(kmeans.inertia_), 4),
        "features_used": feature_cols,
        "scaled": True,
    }


def _assign_rfm_segment(row: pd.Series) -> str:
    r, f, m = int(row["R_Score"]), int(row["F_Score"]), int(row["M_Score"])
    if r >= 3 and f >= 3 and m >= 3:
        return "Champions"
    if f >= 3 and m >= 2:
        return "Loyal"
    if r <= 2 and f <= 2:
        return "At Risk"
    return "Potential"


def calculate_rfm_scores(
    filepath: str,
    customer_col: str,
    date_col: str,
    revenue_col: str,
) -> dict:
    """Segments customers by Recency, Frequency, and Monetary value with quantile scores.

    Args:
        filepath: Parquet filename in the sandbox directory.
        customer_col: Customer identifier column.
        date_col: Transaction/order date column.
        revenue_col: Numeric revenue/amount column.

    Returns:
        Dictionary with RFM summary stats, segment counts, and total customers.
    """
    df = load_parquet(filepath)
    required = [customer_col, date_col, revenue_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        return {
            "error": f"Missing required columns: {missing}. Available: {df.columns.tolist()}"
        }

    work = df[required].copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work[revenue_col] = pd.to_numeric(work[revenue_col], errors="coerce")
    work = work.dropna(subset=required)
    if work.empty:
        return {"error": "No valid rows remain after parsing date and revenue columns."}

    max_date = work[date_col].max()
    rfm = work.groupby(customer_col).agg(
        Recency=(date_col, lambda x: int((max_date - x.max()).days)),
        Frequency=(date_col, "count"),
        Monetary=(revenue_col, "sum"),
    )

    n_cust = len(rfm)
    if n_cust >= 4:
        rfm["R_Score"] = pd.qcut(rfm["Recency"].rank(method="first"), 4, labels=[4, 3, 2, 1]).astype(int)
        rfm["F_Score"] = pd.qcut(rfm["Frequency"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
        rfm["M_Score"] = pd.qcut(rfm["Monetary"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
    else:
        rfm["R_Score"] = 2
        rfm["F_Score"] = 2
        rfm["M_Score"] = 2

    rfm["Segment"] = rfm.apply(_assign_rfm_segment, axis=1)
    segment_counts = {str(k): int(v) for k, v in rfm["Segment"].value_counts().items()}

    summary_raw = rfm[["Recency", "Frequency", "Monetary"]].describe().to_dict()
    summary_clean = {
        col: {stat: round(float(val), 4) for stat, val in stats.items()}
        for col, stats in summary_raw.items()
    }

    return {
        "total_customers": int(n_cust),
        "segments": segment_counts,
        "summary": summary_clean,
    }


def detect_anomalies_isolation_forest(
    filepath: str,
    metric_cols: list[str],
    contamination: float = 0.05,
) -> dict:
    """Uses standardized IsolationForest to detect univariate or multivariate anomalies.

    Args:
        filepath: Parquet filename in the sandbox directory.
        metric_cols: One or more numeric columns to evaluate jointly.
        contamination: Expected proportion of anomalies in (0, 0.5].

    Returns:
        Dictionary with anomaly count, rate, metrics used, and top 20 anomalous rows.
    """
    if not metric_cols:
        return {"error": "metric_cols must contain at least one numeric column."}
    if not (0.0 < contamination <= 0.5):
        return {"error": f"contamination must be in (0, 0.5]; got {contamination}."}

    df = load_parquet(filepath)
    missing = [c for c in metric_cols if c not in df.columns]
    if missing:
        return {"error": f"Missing columns: {missing}"}

    non_numeric = [c for c in metric_cols if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        return {"error": f"IsolationForest requires numeric columns; non-numeric: {non_numeric}"}

    X_raw = df[metric_cols].to_numpy(dtype=float)
    X_imputed = SimpleImputer(strategy="median").fit_transform(X_raw)
    X_scaled = StandardScaler().fit_transform(X_imputed)

    iso = IsolationForest(contamination=contamination, random_state=42)
    preds = iso.fit_predict(X_scaled)
    scores = iso.decision_function(X_scaled)

    context_cols = [
        c for c in df.columns if c not in metric_cols and (c.lower() == "date" or "date" in c.lower() or "id" in c.lower())
    ][:2]

    anomaly_mask = preds == -1
    anomaly_df = df.loc[anomaly_mask, context_cols + metric_cols].copy()
    anomaly_df["anomaly_score"] = scores[anomaly_mask]
    anomaly_df = anomaly_df.sort_values("anomaly_score", ascending=True).head(20)

    anomalous_records = [
        {col: _to_json_scalar(val) for col, val in row.items()}
        for row in anomaly_df.to_dict(orient="records")
    ]

    anomaly_count = int(np.sum(anomaly_mask))
    total_rows = len(df)
    return {
        "anomaly_count": anomaly_count,
        "anomaly_rate_pct": round(anomaly_count / total_rows * 100.0, 2) if total_rows else 0.0,
        "total_rows": total_rows,
        "metrics_used": metric_cols,
        "contamination": float(contamination),
        "anomalies": anomalous_records,
    }


def calculate_z_scores(filepath: str, metric_col: str) -> dict:
    """Uses scipy.stats.zscore to flag data points >3 standard deviations from the mean.

    Args:
        filepath: Parquet filename in the sandbox directory.
        metric_col: Numeric column to analyze for extreme values.

    Returns:
        Dictionary with outlier count, valid row stats, and up to 20 extreme records.
    """
    df = load_parquet(filepath)
    if metric_col not in df.columns:
        return {"error": f"Column '{metric_col}' not found."}
    if not pd.api.types.is_numeric_dtype(df[metric_col]):
        return {"error": f"Column '{metric_col}' must be numeric."}

    total_rows = len(df)
    valid_series = pd.to_numeric(df[metric_col], errors="coerce").dropna()
    valid_rows = len(valid_series)
    if valid_rows == 0:
        return {"error": f"Column '{metric_col}' has no valid numeric values."}

    mean_val = float(valid_series.mean())
    std_val = float(valid_series.std(ddof=0))
    if std_val == 0.0:
        return {
            "outlier_count_gt_3_std": 0,
            "total_rows": total_rows,
            "valid_rows": valid_rows,
            "mean": round(mean_val, 4),
            "std": 0.0,
            "metric": metric_col,
            "outliers": [],
            "note": "Series has zero variance; no z-score outliers can be computed.",
        }

    zs = zscore(valid_series.to_numpy(dtype=float))
    outlier_mask = np.abs(zs) > 3.0
    date_col = _detect_date_col(df)

    outlier_idx = valid_series.index[outlier_mask]
    outlier_rows = []
    for pos, idx in enumerate(outlier_idx):
        entry = {
            "row_index": int(idx) if isinstance(idx, (int, np.integer)) else str(idx),
            "value": round(float(valid_series.loc[idx]), 4),
            "z_score": round(float(zs[np.where(outlier_mask)[0][pos]]), 4),
        }
        if date_col is not None:
            entry[date_col] = _to_json_scalar(df.loc[idx, date_col])
        outlier_rows.append(entry)

    outlier_rows.sort(key=lambda r: abs(r["z_score"]), reverse=True)

    return {
        "outlier_count_gt_3_std": int(np.sum(outlier_mask)),
        "total_rows": total_rows,
        "valid_rows": valid_rows,
        "mean": round(mean_val, 4),
        "std": round(std_val, 4),
        "metric": metric_col,
        "outliers": outlier_rows[:20],
    }


def _vectorize_texts(texts: list[str], ngram_range: tuple[int, int] = (1, 1)):
    """Fit CountVectorizer with min_df=2, falling back to min_df=1 for short corpora."""
    for min_df in (2, 1):
        try:
            vectorizer = CountVectorizer(
                max_df=0.95 if min_df == 2 else 1.0,
                min_df=min_df,
                ngram_range=ngram_range,
                stop_words="english",
            )
            X = vectorizer.fit_transform(texts)
            if X.shape[1] > 0:
                return vectorizer, X
        except ValueError:
            continue
    return None, None


def extract_topics(filepath: str, text_column: str, n_topics: int = 5) -> dict:
    """Uses LatentDirichletAllocation (LDA) to group text entries into thematic topics.

    Args:
        filepath: Parquet filename in the sandbox directory.
        text_column: Text column to model.
        n_topics: Number of topics to extract (must be >= 1).

    Returns:
        Dictionary mapping topic labels to their top keywords.
    """
    if n_topics < 1:
        return {"error": "n_topics must be at least 1."}

    df = load_parquet(filepath)
    if text_column not in df.columns:
        return {"error": f"Column '{text_column}' not found."}

    texts = [t.strip() for t in df[text_column].dropna().astype(str).tolist() if t.strip()]
    if not texts:
        return {"error": f"Column '{text_column}' contains no non-empty text entries."}

    vectorizer, X = _vectorize_texts(texts, ngram_range=(1, 1))
    if vectorizer is None or X is None:
        return {"error": f"Insufficient vocabulary in '{text_column}' to extract topics."}

    effective_topics = min(int(n_topics), X.shape[0], X.shape[1])
    lda = LatentDirichletAllocation(n_components=effective_topics, random_state=42)
    lda.fit(X)

    feature_names = vectorizer.get_feature_names_out()
    topics = {}
    for topic_idx, topic in enumerate(lda.components_):
        top_words = [str(feature_names[i]) for i in topic.argsort()[:-6:-1]]
        topics[f"Topic {topic_idx + 1}"] = top_words

    return {"topics": topics, "n_topics": effective_topics, "documents_analyzed": len(texts)}


def get_top_ngrams(filepath: str, text_column: str, n: int) -> dict:
    """Uses CountVectorizer to find the most frequent multi-word phrases (n-grams).

    Args:
        filepath: Parquet filename in the sandbox directory.
        text_column: Text column to inspect.
        n: N-gram length (must be >= 1).

    Returns:
        Dictionary containing the top 10 n-grams and their frequencies.
    """
    if n < 1:
        return {"error": "n must be at least 1."}

    df = load_parquet(filepath)
    if text_column not in df.columns:
        return {"error": f"Column '{text_column}' not found."}

    texts = [t.strip() for t in df[text_column].dropna().astype(str).tolist() if t.strip()]
    if not texts:
        return {"error": f"Column '{text_column}' contains no non-empty text entries."}

    vectorizer, X = _vectorize_texts(texts, ngram_range=(n, n))
    if vectorizer is None or X is None:
        return {"error": f"No {n}-grams could be extracted from '{text_column}'."}

    sum_words = np.asarray(X.sum(axis=0)).ravel()
    vocab = vectorizer.vocabulary_
    words_freq = sorted(
        ((str(word), int(sum_words[idx])) for word, idx in vocab.items()),
        key=lambda x: x[1],
        reverse=True,
    )
    return {"top_ngrams": words_freq[:10], "n": int(n), "documents_analyzed": len(texts)}


def _safe_corr_pair(x: np.ndarray, y: np.ndarray) -> dict:
    n = len(x)
    if n < 3 or np.std(x) == 0 or np.std(y) == 0:
        return {
            "n": n,
            "pearson_r": None,
            "pearson_p_value": None,
            "spearman_rho": None,
            "spearman_p_value": None,
            "significant_at_0_05": False,
        }
    p_r, p_val = pearsonr(x, y)
    s_rho, s_val = spearmanr(x, y)
    return {
        "n": n,
        "pearson_r": round(float(p_r), 4),
        "pearson_p_value": round(float(p_val), 6),
        "spearman_rho": round(float(s_rho), 4),
        "spearman_p_value": round(float(s_val), 6),
        "significant_at_0_05": bool(p_val < 0.05),
    }


def calculate_correlation_matrix(filepath: str, cols: list[str]) -> dict:
    """Computes pairwise Pearson and Spearman correlations with p-values and sample sizes.

    Args:
        filepath: Parquet filename in the sandbox directory.
        cols: At least two numeric columns to correlate.

    Returns:
        Dictionary with pairwise statistics and nested Pearson/Spearman correlation matrices.
    """
    if len(cols) < 2:
        return {"error": "Provide at least 2 numeric columns for correlation analysis."}

    df = load_parquet(filepath)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        return {"error": f"Columns not found: {missing}"}

    non_numeric = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        return {"error": f"Correlation requires numeric columns; non-numeric: {non_numeric}"}

    pearson_matrix: dict[str, dict[str, float | None]] = {c: {} for c in cols}
    spearman_matrix: dict[str, dict[str, float | None]] = {c: {} for c in cols}
    pairwise: list[dict] = []

    for i, col_a in enumerate(cols):
        pearson_matrix[col_a][col_a] = 1.0
        spearman_matrix[col_a][col_a] = 1.0
        for col_b in cols[i + 1 :]:
            clean = df[[col_a, col_b]].dropna()
            stats = _safe_corr_pair(
                clean[col_a].to_numpy(dtype=float), clean[col_b].to_numpy(dtype=float)
            )
            pearson_matrix[col_a][col_b] = stats["pearson_r"]
            pearson_matrix[col_b][col_a] = stats["pearson_r"]
            spearman_matrix[col_a][col_b] = stats["spearman_rho"]
            spearman_matrix[col_b][col_a] = stats["spearman_rho"]
            pairwise.append({"col_a": col_a, "col_b": col_b, **stats})

    return {
        "columns": cols,
        "pairwise": pairwise,
        "pearson_matrix": pearson_matrix,
        "spearman_matrix": spearman_matrix,
        "statistical_note": "Correlation measures association, not causation.",
    }


def run_linear_regression(
    filepath: str,
    independent_vars: list[str],
    dependent_var: str,
) -> dict:
    """Fits single or multi-predictor OLS linear regression via statsmodels.

    Args:
        filepath: Parquet filename in the sandbox directory.
        independent_vars: One or more numeric predictor column names.
        dependent_var: Numeric target column name.

    Returns:
        Dictionary with R-squared, adjusted R-squared, F-stat, coefficients, p-values,
        95% confidence intervals, residual standard error, and sample size.
    """
    if not independent_vars:
        return {"error": "independent_vars must contain at least one numeric column."}

    df = load_parquet(filepath)
    all_cols = list(dict.fromkeys(independent_vars + [dependent_var]))
    missing = [c for c in all_cols if c not in df.columns]
    if missing:
        return {"error": f"Columns not found: {missing}"}

    non_numeric = [c for c in all_cols if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        return {"error": f"Regression requires numeric columns; non-numeric: {non_numeric}"}

    clean_df = df[all_cols].dropna()
    n_obs = len(clean_df)
    if n_obs <= len(independent_vars) + 2:
        return {
            "error": (
                f"Insufficient rows ({n_obs}) for {len(independent_vars)} predictor(s); "
                f"need at least {len(independent_vars) + 3}."
            )
        }

    X = sm.add_constant(clean_df[independent_vars].astype(float), has_constant="add")
    y = clean_df[dependent_var].astype(float)

    model = sm.OLS(y, X).fit()
    ci_df = model.conf_int(alpha=0.05)

    return {
        "dependent_var": dependent_var,
        "independent_vars": independent_vars,
        "n_observations": int(n_obs),
        "r_squared": round(float(model.rsquared), 6),
        "adj_r_squared": round(float(model.rsquared_adj), 6),
        "f_statistic": _to_json_scalar(model.fvalue),
        "f_pvalue": _to_json_scalar(model.f_pvalue),
        "residual_std_error": round(float(np.sqrt(model.mse_resid)), 4),
        "coefficients": {str(k): round(float(v), 6) for k, v in model.params.items()},
        "p_values": {str(k): _to_json_scalar(v) for k, v in model.pvalues.items()},
        "conf_int_95": {
            str(idx): [round(float(row.iloc[0]), 6), round(float(row.iloc[1]), 6)]
            for idx, row in ci_df.iterrows()
        },
        "statistical_note": "Regression coefficients reflect statistical association, not causation.",
    }


def generate_cohort_retention_matrix(
    filepath: str,
    entity_col: str,
    acquisition_date_col: str,
    activity_date_col: str,
) -> dict:
    """Generates a monthly cohort retention matrix of both counts and retention percentages.

    Args:
        filepath: Parquet filename in the sandbox directory.
        entity_col: Column identifying the unique entity (e.g. customer_id).
        acquisition_date_col: Column with each entity's acquisition/signup date.
        activity_date_col: Column with each activity/order date.

    Returns:
        Dictionary with cohort_counts, cohort_retention_pct, cohort_sizes, entity_col,
        and count of dropped rows where activity preceded acquisition.
    """
    df = load_parquet(filepath)
    required = [entity_col, acquisition_date_col, activity_date_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        return {
            "error": f"Missing required columns: {missing}. Available: {df.columns.tolist()}"
        }

    work = df[required].copy()
    work[acquisition_date_col] = pd.to_datetime(work[acquisition_date_col], errors="coerce")
    work[activity_date_col] = pd.to_datetime(work[activity_date_col], errors="coerce")
    work = work.dropna(subset=required)
    if work.empty:
        return {"error": "No valid rows remain after parsing cohort date columns."}

    work["CohortMonth"] = work[acquisition_date_col].dt.to_period("M")
    work["ActivityMonth"] = work[activity_date_col].dt.to_period("M")
    work["CohortIndex"] = (work["ActivityMonth"] - work["CohortMonth"]).apply(lambda x: x.n)

    neg_mask = work["CohortIndex"] < 0
    dropped_negative = int(neg_mask.sum())
    work = work.loc[~neg_mask]
    if work.empty:
        return {"error": "No rows remain after filtering negative cohort offsets."}

    cohort_data = (
        work.groupby(["CohortMonth", "CohortIndex"])[entity_col].nunique().reset_index()
    )
    cohort_pivot = cohort_data.pivot(index="CohortMonth", columns="CohortIndex", values=entity_col)

    cohort_counts: dict[str, dict[int, int]] = {}
    cohort_retention_pct: dict[str, dict[int, float]] = {}
    cohort_sizes: dict[str, int] = {}

    for period, row in cohort_pivot.iterrows():
        key = str(period)
        valid = row.dropna()
        counts_map = {int(col): int(val) for col, val in valid.items()}
        cohort_counts[key] = counts_map
        base = float(counts_map.get(0, max(counts_map.values()) if counts_map else 0))
        cohort_sizes[key] = int(base)
        cohort_retention_pct[key] = (
            {col: round(val / base * 100.0, 2) for col, val in counts_map.items()}
            if base > 0
            else {}
        )

    return {
        "entity_col": entity_col,
        "cohort_counts": cohort_counts,
        "cohort_retention_pct": cohort_retention_pct,
        "cohort_sizes": cohort_sizes,
        "dropped_negative_offset_rows": dropped_negative,
    }
