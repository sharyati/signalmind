"""Wiring + the full reproducible pipeline (used by scripts/run_pipeline.py and by the Streamlit app)."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from agents.base_agent import AgentContext
from agents.orchestrator import Orchestrator
from config import Paths, Settings
from database.document_repository import DocumentRepository
from database.hypothesis_repository import HypothesisRepository
from database.sqlite_manager import Database
from ingestion.ingestion_pipeline import IngestionPipeline
from knowledge_graph.entity_store import EntityStore
from knowledge_graph.graph_builder import build_graph, load_graph, save_graph
from knowledge_graph.graph_metrics import compute_metrics
from llm.model_manager import ModelManager
from nlp.embeddings import get_backend
from nlp.entity_extraction import EntityExtractor, spacy_available
from nlp.nlp_pipeline import NLPPipeline
from intelligence.hypothesis_engine import generate_hypotheses
from prediction.emerging_signals import load_signals, save_signals, scan_history
from retrieval.answer_generator import AnswerGenerator
from retrieval.retrieval_pipeline import RetrievalPipeline
from retrieval.vector_store import open_store


@dataclass
class Services:
    paths: Paths
    settings: Settings
    db: Database
    backend: object
    store: object
    models: ModelManager
    retrieval: RetrievalPipeline
    answers: AnswerGenerator
    hypotheses: HypothesisRepository
    docs: DocumentRepository
    entities: EntityStore
    _graph: object = None
    _cache: dict = None

    def graph(self):
        if self._graph is None:
            self._graph = load_graph(self.paths.graph_file)
        return self._graph

    def set_graph(self, G):
        self._graph = G

    def orchestrator(self) -> Orchestrator:
        ctx = AgentContext(self.db, self.settings, self.retrieval, self.answers, self.models, self.graph,
                           lambda: load_signals(self.db), self.hypotheses, self._cache)
        return Orchestrator(ctx)

    def backends_info(self) -> dict:
        return {"embedding_backend": self.backend.name, "vector_store": self.store.kind, "spacy_ner": spacy_available(),
                "llm": self.models.status()["message"]}


def build_services(data_dir: str | Path | None = None, overrides: dict | None = None) -> Services:
    paths = Paths(data_dir).ensure()
    settings = Settings.load(paths)
    for k, v in (overrides or {}).items():
        setattr(settings, k, v)
    db = Database(paths.db)
    backend = get_backend(settings, paths)
    store = open_store(settings, paths)
    models = ModelManager(settings)
    holder = {}
    svc_graph = lambda: holder["svc"].graph()
    retrieval = RetrievalPipeline(db, settings, backend, store, svc_graph)
    svc = Services(paths, settings, db, backend, store, models, retrieval, AnswerGenerator(db, settings, models),
                   HypothesisRepository(db), DocumentRepository(db), EntityStore(db), None, {})
    holder["svc"] = svc
    return svc


def run_full_pipeline(svc: Services, input_dir: str | Path | None = None, force: bool = False, progress=None,
                      write_reports: bool = True) -> dict:
    """Ingest -> NLP -> embeddings -> vectors -> topics -> graph -> metrics -> signals -> hypotheses -> reports."""
    t0 = time.perf_counter()
    p = lambda f, m: progress(f, m) if progress else None
    out: dict = {"steps": {}}
    ing = IngestionPipeline(svc.db, svc.paths)
    if input_dir:
        p(0.02, "Ingesting documents")
        res = ing.ingest_directory(input_dir)
        out["steps"]["ingestion"] = {s: sum(r["status"] == s for r in res) for s in ("ingested", "duplicate", "failed")}
        out["ingestion_errors"] = [r for r in res if r["status"] == "failed"]
    if force:
        for d in svc.docs.list():
            svc.docs.update(d["document_id"], processing_status="pending") if d["extraction_status"] == "ok" else None
    svc.db.set_meta("embedding_backend", svc.backend.name)
    nlp = NLPPipeline(svc.db, svc.paths, svc.settings, EntityExtractor())
    p(0.1, "NLP: entities, events, relations")
    out["steps"]["nlp"] = nlp.run(force=force, progress=lambda f, m: p(0.1 + 0.4 * f, m))
    p(0.55, "Embeddings and vector store")
    out["steps"]["embeddings"] = nlp.index_chunks(svc.backend, svc.store)
    p(0.62, "Topic discovery")
    topics = nlp.build_topics()
    out["steps"]["topics"] = {"k": topics.get("k"), "labels": [t["label"] for t in topics["topics"]]}
    p(0.7, "Knowledge graph")
    G = build_graph(svc.db)
    save_graph(G, svc.paths.graph_file)
    svc.set_graph(G)
    m = compute_metrics(G, svc.settings.random_seed)
    out["steps"]["graph"] = {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(), "edge_types": m["edge_types"], "components": m["n_components"],
                             "communities": len(m["communities"])}
    p(0.8, "Trend analysis and early-warning signals")
    sig = scan_history(svc.db, G, svc.settings)
    save_signals(svc.db, sig)
    out["steps"]["signals"] = {"count": len(sig["signals"]), "emerging": sum(s["classification"] == "emerging_signal" for s in sig["signals"]),
                               "status": sig["meta"].get("status")}
    p(0.9, "Hypotheses")
    svc.hypotheses.delete_all_unreviewed()
    hyps = generate_hypotheses(svc.db, G, sig, svc.settings, svc.models if svc.models.status()["ready"] else None)
    for h in hyps:
        svc.hypotheses.save(h)
    out["steps"]["hypotheses"] = {"count": len(hyps)}
    svc.db.set_meta("last_pipeline_run", {"seconds": round(time.perf_counter() - t0, 2), **svc.backends_info()})
    if write_reports:
        from reports_writer import write_reports as wr
        wr(svc, G, m, sig, hyps, out)
    out["seconds"] = round(time.perf_counter() - t0, 2)
    p(1.0, "Pipeline complete")
    return out
