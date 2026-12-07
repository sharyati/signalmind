"""Neighbourhood / path exploration used by the Knowledge Explorer page and by graph-enhanced RAG."""
from __future__ import annotations

import networkx as nx

from knowledge_graph.graph_schema import ASSOCIATION_EDGE_TYPES, CAUSAL_EDGE_TYPES


def neighborhood(G: nx.MultiDiGraph, center: str, depth: int = 1, edge_types: set[str] | None = None,
                 node_types: set[str] | None = None, max_nodes: int = 80, exclude_edge_types: set[str] | None = None) -> nx.MultiDiGraph:
    """Breadth-first expansion (both directions) from `center`; capped so the view never explodes."""
    if center not in G:
        return nx.MultiDiGraph()
    excl = exclude_edge_types or set()
    seen, frontier = {center}, [center]
    for _ in range(max(1, depth)):
        nxt = []
        for n in frontier:
            cands = []
            for u, v, d in list(G.out_edges(n, data=True)) + list(G.in_edges(n, data=True)):
                if d["edge_type"] in excl or (edge_types and d["edge_type"] not in edge_types):
                    continue
                o = v if u == n else u
                if node_types and G.nodes[o]["node_type"] not in node_types and o != center:
                    continue
                cands.append((d["extraction_confidence"], o))
            for _, o in sorted(cands, key=lambda x: -x[0]):
                if o not in seen and len(seen) < max_nodes:
                    seen.add(o); nxt.append(o)
        frontier = nxt
    return G.subgraph(seen).copy()


def describe_edge(G: nx.MultiDiGraph, u: str, v: str, k: str) -> dict:
    d = G.edges[u, v, k]
    kind = "causal claim (explicit cue in text)" if d["edge_type"] in CAUSAL_EDGE_TYPES else (
        "association only - not evidence of causation" if d["edge_type"] in ASSOCIATION_EDGE_TYPES else "reported relationship")
    return {"source": G.nodes[u]["label"], "relation": d["edge_type"], "target": G.nodes[v]["label"], "kind": kind,
            "document_id": d["source_document_id"], "chunk_id": d.get("chunk_id"), "evidence": d["evidence_text"],
            "timestamp": d.get("event_timestamp"), "timestamp_basis": d.get("timestamp_basis"),
            "confidence": d["extraction_confidence"], "method": d["extraction_method"]}


def edges_of(G: nx.MultiDiGraph, node: str, exclude: set[str] | None = None) -> list[dict]:
    out = []
    for u, v, k, d in list(G.out_edges(node, keys=True, data=True)) + list(G.in_edges(node, keys=True, data=True)):
        if exclude and d["edge_type"] in exclude:
            continue
        out.append(describe_edge(G, u, v, k))
    return sorted(out, key=lambda e: -e["confidence"])


def find_paths(G: nx.MultiDiGraph, a: str, b: str, cutoff: int = 3, max_paths: int = 5,
               exclude_edge_types: set[str] | None = None) -> list[list[dict]]:
    """Shortest simple paths on the undirected projection. Each hop carries its edge type + evidence, so a path is
    never presented without saying what each link actually is (a path is NOT a causal chain)."""
    if a not in G or b not in G or a == b:
        return []
    U = nx.Graph()
    for u, v, k, d in G.edges(keys=True, data=True):
        if exclude_edge_types and d["edge_type"] in exclude_edge_types:
            continue
        if G.nodes[u]["node_type"] == "Document" or G.nodes[v]["node_type"] == "Document":
            continue
        if not U.has_edge(u, v) or d["extraction_confidence"] > U[u][v]["conf"]:
            U.add_edge(u, v, conf=d["extraction_confidence"], key=(u, v, k))
    if a not in U or b not in U:
        return []
    paths = []
    try:
        for p in nx.shortest_simple_paths(U, a, b):
            if len(p) - 1 > cutoff or len(paths) >= max_paths:
                break
            hops = []
            for x, y in zip(p, p[1:]):
                u, v, k = U[x][y]["key"]
                e = describe_edge(G, u, v, k)
                e["from_node"], e["to_node"] = G.nodes[x]["label"], G.nodes[y]["label"]
                hops.append(e)
            paths.append(hops)
    except nx.NetworkXNoPath:
        return []
    return paths
