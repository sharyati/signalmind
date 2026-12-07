"""Graph analytics. Centralities are computed on the entity+event projection (documents/topics removed) so that
'important entity' reflects supply-chain structure, not just how many documents mention it."""
from __future__ import annotations

from collections import Counter

import networkx as nx
import pandas as pd

ENTITY_NODE_TYPES = {"Company", "Organization", "Person", "Location", "Technology", "Component", "Product", "Industry", "Material"}


def analysis_graph(G: nx.MultiDiGraph, include_events: bool = True) -> nx.Graph:
    keep = [n for n, d in G.nodes(data=True) if d["node_type"] in ENTITY_NODE_TYPES or (include_events and d["node_type"] == "Event")]
    H = nx.Graph()
    H.add_nodes_from((n, G.nodes[n]) for n in keep)
    for u, v, d in G.subgraph(keep).edges(data=True):
        if d["edge_type"] in ("PRECEDES",):
            continue
        w = H[u][v]["weight"] + 1 if H.has_edge(u, v) else 1
        H.add_edge(u, v, weight=w)
    return H


def compute_metrics(G: nx.MultiDiGraph, seed: int = 42) -> dict:
    H = analysis_graph(G)
    out = {"n_nodes": G.number_of_nodes(), "n_edges": G.number_of_edges(), "node_types": dict(Counter(d["node_type"] for _, d in G.nodes(data=True))),
           "edge_types": dict(Counter(d["edge_type"] for _, _, d in G.edges(data=True)))}
    if H.number_of_nodes() == 0:
        return {**out, "table": pd.DataFrame(), "communities": [], "n_components": 0}
    deg = nx.degree_centrality(H)
    btw = nx.betweenness_centrality(H, k=min(300, H.number_of_nodes()) if H.number_of_nodes() > 300 else None, seed=seed)
    try:
        pr = nx.pagerank(H, weight="weight")
    except Exception:  # convergence / scipy problems -> degrade gracefully
        pr = {n: float("nan") for n in H}
    clu = nx.clustering(H)
    comps = list(nx.connected_components(H))
    comm_sets = list(nx.community.greedy_modularity_communities(H, weight="weight")) if H.number_of_edges() else [{n} for n in H]
    comm_of = {n: i for i, c in enumerate(comm_sets) for n in c}
    doc_freq = Counter(u for u, v, d in G.edges(data=True) if d["edge_type"] == "MENTIONS" for u in [v])
    rel_counts = Counter()
    for u, v, d in G.edges(data=True):
        if d["edge_type"] not in ("MENTIONS", "RELATED_TO"):
            rel_counts[u] += 1; rel_counts[v] += 1
    ev_freq = Counter()
    for u, v, d in G.edges(data=True):
        if d["edge_type"] == "PARTICIPATES_IN":
            ev_freq[u] += 1
    rows = []
    for n in H:
        if G.nodes[n]["node_type"] == "Event":
            continue
        rows.append({"entity_id": n, "label": G.nodes[n]["label"], "type": G.nodes[n]["node_type"], "degree_centrality": deg[n],
                     "betweenness": btw[n], "pagerank": pr[n], "clustering": clu[n], "component": next(i for i, c in enumerate(comps) if n in c),
                     "community": comm_of.get(n, -1), "relationship_count": rel_counts[n], "document_frequency": doc_freq[n],
                     "event_frequency": ev_freq[n]})
    table = pd.DataFrame(rows).sort_values("pagerank", ascending=False).reset_index(drop=True) if rows else pd.DataFrame()
    communities = [{"id": i, "size": len(c), "members": sorted(G.nodes[n]["label"] for n in c if G.nodes[n]["node_type"] != "Event")[:25]}
                   for i, c in enumerate(comm_sets)]
    return {**out, "table": table, "communities": communities, "n_components": len(comps), "communities_raw": comm_sets}
