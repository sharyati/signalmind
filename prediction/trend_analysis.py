"""Transparent trend statistics on a single count series.

recent window  = last `window` periods;  baseline = all periods before that window.
z-score        = (mean_recent - mean_baseline) / max(std_baseline / sqrt(window), 0.25)   (z-test of the window mean; the 0.25
                 floor stops a flat-zero baseline from producing infinite scores)
pct_change     = (mean_recent - mean_baseline) / mean_baseline    (None when the baseline mean is 0)
slope          = ordinary least-squares slope of count vs period index (numpy polyfit), also normalised by series mean.
Fewer than `min_periods` periods -> status 'insufficient_historical_data' (nothing else is reported as a signal)."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

INSUFFICIENT = "Insufficient historical data"


@dataclass
class TrendResult:
    key: str
    n_periods: int
    status: str
    recent_mean: float = 0.0
    baseline_mean: float = 0.0
    baseline_std: float = 0.0
    zscore: float = 0.0
    pct_change: float | None = None
    slope: float = 0.0
    slope_norm: float = 0.0
    recent_total: int = 0
    new_topic: bool = False
    rolling_mean: list[float] = field(default_factory=list)
    rolling_std: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def rolling_stats(s: pd.Series, window: int) -> tuple[pd.Series, pd.Series]:
    return s.rolling(window, min_periods=1).mean(), s.rolling(window, min_periods=2).std().fillna(0.0)


def analyze_series(s: pd.Series, key: str, window: int = 4, min_periods: int = 6) -> TrendResult:
    n = len(s)
    if n < min_periods or n <= window:
        return TrendResult(key, n, "insufficient_historical_data")
    vals = s.to_numpy(dtype=float)
    recent, base = vals[-window:], vals[:-window]
    rm, bm = float(recent.mean()), float(base.mean())
    bs = float(base.std(ddof=1)) if len(base) > 1 else 0.0
    z = (rm - bm) / max(bs / math.sqrt(window), 0.25)
    slope = float(np.polyfit(np.arange(n), vals, 1)[0]) if n > 1 else 0.0
    rmean, rstd = rolling_stats(s, window)
    return TrendResult(key, n, "ok", rm, bm, bs, round(z, 3), (rm - bm) / bm if bm > 0 else None, slope,
                       slope / (vals.mean() + 1e-9), int(recent.sum()), bool(base.sum() == 0 and recent.sum() > 0),
                       rmean.round(3).tolist(), rstd.round(3).tolist())
