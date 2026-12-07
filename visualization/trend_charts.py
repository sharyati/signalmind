from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from visualization.theme import AMBER, CYAN, plotly_layout


def series_chart(series: list[tuple[str, int]], rolling_mean: list[float] | None = None, rolling_std: list[float] | None = None,
                 title: str = "", recent_from: int | None = None) -> go.Figure:
    x = [p.split("/")[0] for p, _ in series]
    y = [v for _, v in series]
    fig = go.Figure()
    fig.add_bar(x=x, y=y, name="documents / period", marker_color="#2b4a6f")
    if rolling_mean and len(rolling_mean) == len(y):
        fig.add_scatter(x=x, y=rolling_mean, name="rolling mean", line=dict(color=CYAN, width=3))
        if rolling_std and len(rolling_std) == len(y):
            up = [m + s for m, s in zip(rolling_mean, rolling_std)]
            lo = [max(0, m - s) for m, s in zip(rolling_mean, rolling_std)]
            fig.add_scatter(x=x + x[::-1], y=up + lo[::-1], fill="toself", fillcolor="rgba(34,211,238,0.12)", line=dict(width=0), name="±1 rolling std", hoverinfo="skip")
    if recent_from is not None and 0 <= recent_from < len(x):
        fig.add_vrect(x0=x[recent_from], x1=x[-1], fillcolor=AMBER, opacity=0.08, line_width=0)
    return plotly_layout(fig, 320, title)


def multi_series(series_map: dict[str, list[tuple[str, int]]], title: str = "") -> go.Figure:
    fig = go.Figure()
    for k, s in series_map.items():
        fig.add_scatter(x=[p.split("/")[0] for p, _ in s], y=[v for _, v in s], name=k.split("::")[-1].replace("_", " "), mode="lines+markers")
    return plotly_layout(fig, 340, title)
