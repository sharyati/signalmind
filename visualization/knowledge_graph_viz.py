"""Plotly network view of a (small) filtered subgraph. Deterministic spring layout; edges coloured by evidence type."""
from __future__ import annotations

import networkx as nx
import plotly.graph_objects as go

from knowledge_graph.graph_schema import ASSOCIATION_EDGE_TYPES, CAUSAL_EDGE_TYPES, NODE_COLORS
from visualization.theme import AMBER, MUTED, plotly_layout


def graph_figure(H: nx.MultiDiGraph, highlight: str | None = None, height: int = 560) -> go.Figure:
    if H.number_of_nodes() == 0:
        return plotly_layout(go.Figure(), height)
    U = nx.Graph(H)
    pos = nx.spring_layout(U, seed=42, k=1.2 / max(1, len(U) ** 0.5), iterations=80)
    nbrs = set(U.neighbors(highlight)) | {highlight} if highlight in U else set()
    fig = go.Figure()
    for style, color, dash in (("reported", "#4a5f86", "solid"), ("association", "#2b3b5c", "dot"), ("causal", AMBER, "solid")):
        xs, ys = [], []
        for u, v, d in H.edges(data=True):
            kind = "causal" if d["edge_type"] in CAUSAL_EDGE_TYPES else "association" if d["edge_type"] in ASSOCIATION_EDGE_TYPES else "reported"
            if kind != style:
                continue
            xs += [pos[u][0], pos[v][0], None]; ys += [pos[u][1], pos[v][1], None]
        if xs:
            fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(width=1.4, color=color, dash=dash), hoverinfo="skip", name=f"{style} edges", showlegend=True)
    for t in sorted({d["node_type"] for _, d in H.nodes(data=True)}):
        ns = [n for n, d in H.nodes(data=True) if d["node_type"] == t]
        fig.add_scatter(x=[pos[n][0] for n in ns], y=[pos[n][1] for n in ns], mode="markers+text", name=t,
                        text=[H.nodes[n]["label"][:22] if (not nbrs or n in nbrs) else "" for n in ns], textposition="top center", textfont=dict(size=10, color=MUTED),
                        marker=dict(size=[22 if n == highlight else 13 for n in ns], color=NODE_COLORS.get(t, "#94a3b8"),
                                    opacity=[1.0 if (not nbrs or n in nbrs) else 0.25 for n in ns], line=dict(width=[3 if n == highlight else 0 for n in ns], color="white")),
                        hovertext=[f"{H.nodes[n]['label']} ({t})" for n in ns], hoverinfo="text")
    fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
    return plotly_layout(fig, height)
