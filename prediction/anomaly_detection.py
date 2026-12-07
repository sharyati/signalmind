"""Anomaly detection: (A) z-score flags from trend_analysis, (B) Isolation Forest over per-series aggregate features.
Isolation Forest compares SERIES with each other (cross-sectional) - it needs enough series (>= 8) to be meaningful."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from prediction.trend_analysis import TrendResult

FEATURES = ["recent_mean", "baseline_mean", "baseline_std", "slope_norm", "zscore", "acceleration", "recent_sources"]


def zscore_flags(results: list[TrendResult], threshold: float = 2.0) -> dict[str, bool]:
    return {r.key: (r.status == "ok" and r.zscore >= threshold) for r in results}


def feature_matrix(results: list[TrendResult], series: dict[str, pd.Series], sources: dict[str, float]) -> pd.DataFrame:
    rows = {}
    for r in results:
        if r.status != "ok":
            continue
        v = series[r.key].to_numpy(dtype=float)
        half = len(v) // 2
        rows[r.key] = {"recent_mean": r.recent_mean, "baseline_mean": r.baseline_mean, "baseline_std": r.baseline_std,
                       "slope_norm": r.slope_norm, "zscore": r.zscore, "acceleration": float(v[half:].mean() - v[:half].mean()),
                       "recent_sources": sources.get(r.key, 0.0)}
    return pd.DataFrame.from_dict(rows, orient="index", columns=FEATURES)


def isolation_scores(X: pd.DataFrame, contamination: float = 0.1, seed: int = 42, min_series: int = 8) -> pd.DataFrame:
    """Returns DataFrame[index=key, anomaly_score in 0..1 (higher = more unusual), is_outlier]. Empty when too few series."""
    if len(X) < min_series:
        return pd.DataFrame(columns=["anomaly_score", "is_outlier"])
    Z = StandardScaler().fit_transform(X.to_numpy(dtype=float))
    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=seed).fit(Z)
    raw = -iso.score_samples(Z)
    score = (raw - raw.min()) / (raw.max() - raw.min() + 1e-12)
    return pd.DataFrame({"anomaly_score": score, "is_outlier": iso.predict(Z) == -1}, index=X.index)
