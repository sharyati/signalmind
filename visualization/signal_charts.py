from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from visualization.theme import CLASS_COLOR, plotly_layout


def signal_distribution(signals: list[dict]) -> go.Figure:
    df = pd.DataFrame([{"class": s["classification"].replace("_", " "), "type": s["signal_type"]} for s in signals])
    if df.empty:
        return plotly_layout(go.Figure(), 280)
    g = df.groupby(["type", "class"]).size().reset_index(name="n")
    return plotly_layout(px.bar(g, x="type", y="n", color="class", barmode="stack"), 300)


def detection_timeline(timeline: list[dict]) -> go.Figure:
    df = pd.DataFrame(timeline)
    fig = go.Figure()
    if not df.empty:
        fig.add_bar(x=df.as_of, y=df.emerging, name="emerging signals", marker_color=CLASS_COLOR["emerging_signal"])
        fig.add_bar(x=df.as_of, y=df.anomalies, name="statistical anomalies only", marker_color=CLASS_COLOR["statistical_anomaly"])
    fig.update_layout(barmode="stack")
    return plotly_layout(fig, 300, "Signals detected as of each date (back-test)")


def zscore_bars(signals: list[dict], top: int = 12) -> go.Figure:
    rows = [s for s in signals if s.get("zscore") is not None][:top]
    fig = go.Figure(go.Bar(x=[s["zscore"] for s in rows][::-1], y=[s["subject_label"][:38] for s in rows][::-1], orientation="h",
                           marker_color=[CLASS_COLOR[s["classification"]] for s in rows][::-1]))
    return plotly_layout(fig, 360, "Strongest signals (z-score)")
