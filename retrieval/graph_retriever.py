"""Mode 3 ingredient: knowledge-graph evidence ranker.

question -> seed entities (gazetteer/alias match) and seed events (event types named in the question)
         -> nodes within `depth` hops (document/topic nodes and MENTIONS/RELATED_TO edges are NOT traversed)
         -> every traversed edge contributes its own evidence chunk, weighted by edge type, extraction confidence and distance.
Edge weights reflect how strong the *reported* relationship is; association-only edges (CONNECTED_TO, PRECEDES) get low weight,
and no edge is treated as causal unless its type is CAUSED_BY (explicit causal cue in the source text)."""
from __future__ import annotations

from collections import defaultdict

import networkx as nx

from knowledge_graph.entity_store import EntityStore
from knowledge_graph.graph_explorer import describe_edge, find_paths
from nlp.event_extraction import find_triggers
from retrieval.vector_store import _predicate, date_ordinal

EDGE_WEIGHT = {"AFFECTS": 1.0, "CAUSED_BY": 1.0, "MANUFACTURES": 0.9, "SUPPLIES": 0.9, "USES": 0.9, "LOCATED_IN": 0.6,
               "REPORTS": 0.7, "EXPERIENCES": 0.7, "PARTICIPATES_IN": 0.5, "OCCURS_IN": 0.4, "PRECEDES": 0.3, "CONNECTED_TO": 0.25}
SKIP = {"MENTIONS", "RELATED_TO"}


class GraphRetriever:
    def __init__(self, db, entity_store: EntityStore, get_graph):
        self.db, self.es, self.get_graph = db, entity_store, get_graph
        self._cache_id, self._U = None, None

    def _undirected(self, G):
        if self._cache_id != id(G):
            U = nx.Graph()
            for u, v, d in G.edges(data=True):
                if d["edge_type"] in SKIP:
                    continue
                U.add_edge(u, v)
            self._U, self._cache_id = U, id(G)
        return self._U

    def retrieve(self, question: str, depth: int = 2, k: int = 30, filters: dict | None = None) -> dict:
        G = self.get_graph()
        empty = {"chunks": [], "relationships": [], "paths": [], "entities": [], "events": [], "seeds": [], "seed_events": []}
        if G is None or G.number_of_nodes() == 0:
            return empty
        seeds = [s for s in self.es.find_in_text(question) if s in G]
        q_types = [t for t, _, _ in find_triggers(question)]
        seed_events: list[str] = []
        if q_types:
            for n, d in G.nodes(data=True):
                if d["node_type"] != "Event" or d["event_type"] not in q_types:
                    continue
                if seeds and not any(G.has_edge(s, n) for s in seeds):
                    continue
                seed_events.append(n)
            seed_events = sorted(seed_events, key=lambda n: -G.nodes[n].get("confidence", 0))[:60]
        start = list(dict.fromkeys(seeds + seed_events))
        if not start:
            return {**empty, "seeds": seeds}
        U = self._undirected(G)
        start = [s for s in start if s in U]
        dist: dict[str, float] = {}
        if start:
            dist = nx.multi_source_dijkstra_path_length(U, start, cutoff=max(1, depth))
        ok = _predicate(filters) if filters else None
        doc_meta = {}
        if ok:
            for r in self.db.query("SELECT document_id, publication_date, document_category FROM documents"):
                doc_meta[r["document_id"]] = {"document_id": r["document_id"], "category": r["document_category"],
                                              "pub_ord": date_ordinal(r["publication_date"])}
        chunk_score: dict[str, float] = defaultdict(float)
        contrib: list[tuple[float, tuple]] = []
        for u, v, key, d in G.edges(keys=True, data=True):
            if d["edge_type"] in SKIP or u not in dist or v not in dist or not d.get("chunk_id"):
                continue
            if ok and not ok(doc_meta.get(d["source_document_id"], {})):
                continue
            s = EDGE_WEIGHT.get(d["edge_type"], 0.3) * d["extraction_confidence"] / (1 + min(dist[u], dist[v]))
            chunk_score[d["chunk_id"]] += s
            contrib.append((s, (u, v, key)))
        ranked = sorted(chunk_score.items(), key=lambda x: -x[1])[:k]
        rels = []
        for s, (u, v, key) in sorted(contrib, key=lambda x: -x[0]):
            if G.edges[u, v, key]["edge_type"] in ("CONNECTED_TO", "PARTICIPATES_IN", "OCCURS_IN"):
                continue
            rels.append(describe_edge(G, u, v, key))
            if len(rels) >= 25:
                break
        paths = []
        ent_seeds = [s for s in seeds if G.nodes[s]["node_type"] != "Event"]
        for i in range(len(ent_seeds)):
            for j in range(i + 1, len(ent_seeds)):
                if len(paths) < 3:
                    paths += find_paths(G, ent_seeds[i], ent_seeds[j], cutoff=depth + 1, max_paths=1, exclude_edge_types=SKIP)
        ents = [{"entity_id": n, "label": G.nodes[n]["label"], "type": G.nodes[n]["node_type"], "distance": dist[n]}
                for n in sorted(dist, key=lambda x: dist[x]) if G.nodes[n]["node_type"] not in ("Event", "Document", "Topic")][:25]
        evs = [{"event_id": n, "event_type": G.nodes[n]["event_type"], "date": G.nodes[n].get("event_date") or G.nodes[n].get("publication_date"),
                "polarity": G.nodes[n].get("polarity"), "document_id": G.nodes[n].get("document_id")}
               for n in dist if G.nodes[n]["node_type"] == "Event"][:40]
        return {"chunks": [{"chunk_id": c, "score": s} for c, s in ranked], "relationships": rels, "paths": paths, "entities": ents,
                "events": evs, "seeds": seeds, "seed_events": seed_events}
