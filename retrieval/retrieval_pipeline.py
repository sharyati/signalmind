"""Orchestrates the three retrieval modes and returns one uniform RetrievalResult."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from config import Settings
from database.sqlite_manager import Database
from knowledge_graph.entity_store import EntityStore
from retrieval.bm25_retriever import BM25Retriever
from retrieval.citation_manager import best_excerpt
from retrieval.graph_retriever import GraphRetriever
from retrieval.hybrid_retriever import dedupe_chunks, rrf_fuse
from retrieval.vector_retriever import VectorRetriever

MODES = ("vector", "hybrid", "graph")
MODE_LABELS = {"vector": "Vector RAG", "hybrid": "Hybrid RAG (vector + BM25)", "graph": "Graph-enhanced RAG"}


@dataclass
class RetrievalResult:
    question: str
    mode: str
    chunks: list[dict] = field(default_factory=list)
    entities: list[dict] = field(default_factory=list)
    relationships: list[dict] = field(default_factory=list)
    paths: list = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    timings: dict = field(default_factory=dict)

    @property
    def doc_ids(self) -> list[str]:
        """Documents in first-appearance (rank) order."""
        seen, out = set(), []
        for c in self.chunks:
            d = c["meta"].get("document_id")
            if d and d not in seen:
                seen.add(d); out.append(d)
        return out


class RetrievalPipeline:
    def __init__(self, db: Database, settings: Settings, backend, store, get_graph):
        self.db, self.settings = db, settings
        self.vector = VectorRetriever(backend, store)
        self.bm25 = BM25Retriever(db)
        self.entities = EntityStore(db)
        self.graph = GraphRetriever(db, self.entities, get_graph)

    def _chunk_meta(self, ids: list[str]) -> dict[str, dict]:
        if not ids:
            return {}
        q = ",".join("?" * len(ids))
        rows = self.db.query(f"SELECT c.chunk_id, c.text, c.page, c.document_id, d.document_title, d.source_name, d.publication_date "
                             f"FROM chunks c JOIN documents d USING(document_id) WHERE c.chunk_id IN ({q})", ids)
        return {r["chunk_id"]: r for r in rows}

    def retrieve(self, question: str, mode: str = "graph", top_k: int | None = None, filters: dict | None = None) -> RetrievalResult:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        k = top_k or self.settings.top_k
        pool = max(k * 3, 20)
        s = self.settings
        res = RetrievalResult(question, mode)
        t0 = time.perf_counter()
        t = time.perf_counter(); vec = self.vector.search(question, pool, filters); res.timings["vector_s"] = time.perf_counter() - t
        rankings = {"vector": vec}
        weights = {"vector": s.hybrid_vector_weight, "bm25": s.hybrid_bm25_weight, "graph": 1.0}
        if mode in ("hybrid", "graph"):
            t = time.perf_counter(); rankings["bm25"] = self.bm25.search(question, pool, filters); res.timings["bm25_s"] = time.perf_counter() - t
        if mode == "graph":
            t = time.perf_counter()
            g = self.graph.retrieve(question, s.graph_depth, pool, filters)
            res.timings["graph_s"] = time.perf_counter() - t
            meta = self._chunk_meta([c["chunk_id"] for c in g["chunks"]])
            rankings["graph"] = [{"chunk_id": c["chunk_id"], "score": c["score"], "text": meta[c["chunk_id"]]["text"],
                                  "meta": {k_: meta[c["chunk_id"]][k_] for k_ in ("document_id", "document_title", "source_name", "publication_date", "page")}}
                                 for c in g["chunks"] if c["chunk_id"] in meta]
            res.entities, res.relationships, res.paths, res.events = g["entities"], g["relationships"], g["paths"], g["events"]
            weights["graph"] = 1.0
        t = time.perf_counter()
        if mode == "vector":
            fused = [{"chunk_id": h["chunk_id"], "text": h["text"], "meta": h["meta"], "score": h["score"],
                      "scores": {"vector": h["score"]}, "found_by": ["vector"]} for h in vec]
        else:
            fused = rrf_fuse(rankings, weights, s.rrf_k)
        fused = dedupe_chunks(fused)[:k]
        res.timings["fusion_s"] = time.perf_counter() - t
        for i, c in enumerate(fused, 1):
            c["rank"] = i
            c["excerpt"] = best_excerpt(c["text"], question)
        res.chunks = fused
        if mode != "graph":
            ids = list({c["meta"].get("document_id") for c in fused if c["meta"].get("document_id")})
            res.entities = self._entities_in_chunks(fused)
        res.timings["total_s"] = time.perf_counter() - t0
        return res

    def _entities_in_chunks(self, chunks: list[dict]) -> list[dict]:
        ids = [c["chunk_id"] for c in chunks]
        if not ids:
            return []
        q = ",".join("?" * len(ids))
        rows = self.db.query(f"SELECT e.entity_id, e.canonical_name, e.entity_type, COUNT(*) n FROM mentions m JOIN entities e USING(entity_id) "
                             f"WHERE m.chunk_id IN ({q}) GROUP BY e.entity_id ORDER BY n DESC LIMIT 20", ids)
        return [{"entity_id": r["entity_id"], "label": r["canonical_name"], "type": r["entity_type"], "distance": None} for r in rows]

    def retrieve_documents(self, question: str, mode: str = "hybrid", top_k: int = 5, filters: dict | None = None) -> list[dict]:
        """Document-level retrieval: chunk scores aggregated per document (max)."""
        res = self.retrieve(question, mode, top_k * 4, filters)
        best: dict[str, dict] = {}
        for c in res.chunks:
            d = c["meta"]["document_id"]
            if d not in best or c["score"] > best[d]["score"]:
                best[d] = {"document_id": d, "title": c["meta"].get("document_title"), "score": c["score"], "best_chunk": c["chunk_id"]}
        return sorted(best.values(), key=lambda x: -x["score"])[:top_k]
