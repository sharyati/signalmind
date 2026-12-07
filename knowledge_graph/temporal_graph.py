"""Time-filtered views and snapshots. An edge's time is its event date when known, otherwise its document's
publication date (timestamp_basis says which). Edges with no date are excluded from any date-bounded view."""
from __future__ import annotations

import networkx as nx
import pandas as pd


def filter_graph(G: nx.MultiDiGraph, node_types: set[str] | None = None, edge_types: set[str] | None = None,
                 date_from: str | None = None, date_to: str | None = None, doc_ids: set[str] | None = None,
                 min_confidence: float = 0.0) -> nx.MultiDiGraph:
    H = nx.MultiDiGraph()
    for u, v, k, d in G.edges(keys=True, data=True):
        if edge_types and d["edge_type"] not in edge_types:
            continue
        if doc_ids and d["source_document_id"] not in doc_ids:
            continue
        if d["extraction_confidence"] < min_confidence:
            continue
        ts = d.get("event_timestamp")
        if (date_from or date_to) and not ts:
            continue
        if date_from and ts < date_from:
            continue
        if date_to and ts > date_to:
            continue
        if node_types and (G.nodes[u]["node_type"] not in node_types or G.nodes[v]["node_type"] not in node_types):
            continue
        for n in (u, v):
            if n not in H:
                H.add_node(n, **G.nodes[n])
        H.add_edge(u, v, key=k, **d)
    return H


def edge_dates(G: nx.MultiDiGraph) -> list[str]:
    return sorted({d["event_timestamp"] for _, _, d in G.edges(data=True) if d.get("event_timestamp")})


def monthly_snapshots(G: nx.MultiDiGraph, edge_types: set[str] | None = None) -> pd.DataFrame:
    """Cumulative node/edge counts at each month end (excluding MENTIONS by default to focus on relationships)."""
    et = edge_types or {t for t in {d["edge_type"] for _, _, d in G.edges(data=True)} if t not in ("MENTIONS", "RELATED_TO")}
    ds = edge_dates(G)
    if not ds:
        return pd.DataFrame(columns=["month", "edges", "nodes"])
    months = pd.period_range(ds[0], ds[-1], freq="M")
    rows = []
    for m in months:
        end = (m.end_time.date()).isoformat()
        H = filter_graph(G, edge_types=et, date_to=end)
        rows.append({"month": str(m), "edges": H.number_of_edges(), "nodes": H.number_of_nodes()})
    return pd.DataFrame(rows)


def first_seen_edges(G: nx.MultiDiGraph, edge_types: set[str] | None = None) -> pd.DataFrame:
    """For each (source, edge type, target) the first timestamp it appears + how many documents support it."""
    acc: dict[tuple, dict] = {}
    for u, v, d in G.edges(data=True):
        if edge_types and d["edge_type"] not in edge_types:
            continue
        k = (u, d["edge_type"], v)
        a = acc.setdefault(k, {"first_seen": None, "docs": set(), "n": 0})
        ts = d.get("event_timestamp")
        if ts and (a["first_seen"] is None or ts < a["first_seen"]):
            a["first_seen"] = ts
        a["docs"].add(d["source_document_id"]); a["n"] += 1
    rows = [{"source": u, "source_label": G.nodes[u]["label"], "edge_type": t, "target": v, "target_label": G.nodes[v]["label"],
             "first_seen": a["first_seen"], "n_documents": len(a["docs"]), "n_edges": a["n"]} for (u, t, v), a in acc.items()]
    return pd.DataFrame(rows)
