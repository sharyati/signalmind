"""Per-document NLP (chunks, mentions, events, relations) + corpus-level steps (embeddings, topics)."""
from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict

from config import Paths, Settings
from database.document_repository import DocumentRepository
from database.sqlite_manager import Database, dumps, loads
from knowledge_graph.graph_schema import validate_edge
from nlp.chunking import chunk_document
from nlp.embeddings import EmbeddingCache, LSABackend
from nlp.entity_extraction import EntityExtractor
from nlp.event_extraction import extract_events
from nlp.relation_extraction import extract_causal_links, extract_entity_relations, extract_event_relations
from nlp.text_cleaning import sentence_spans
from nlp.topic_modeling import cluster_documents
from retrieval.vector_store import date_ordinal, sync_store


class NLPPipeline:
    def __init__(self, db: Database, paths: Paths, settings: Settings, extractor: EntityExtractor | None = None):
        self.db, self.paths, self.settings = db, paths, settings
        self.repo = DocumentRepository(db)
        self.extractor = extractor or EntityExtractor()
        self.dropped_edges = 0

    # ------------------------------------------------------------------ per document
    def _type_of(self, ident: str) -> str:
        if ident.startswith("EVT-"):
            return "Event"
        return self.extractor.resolver.entities[ident]["entity_type"]

    def process_document(self, doc_id: str) -> dict:
        row = self.repo.get(doc_id)
        data = json.loads(open(row["text_path"], encoding="utf-8").read())
        pub = row.get("publication_date")
        self.repo.clear_derived(doc_id)
        chunks = chunk_document(doc_id, data["pages"], self.settings.chunk_size_tokens, self.settings.chunk_overlap_tokens)
        self.db.executemany("INSERT OR REPLACE INTO chunks VALUES(?,?,?,?,?,?,?,?)",
                            [(c.chunk_id, c.document_id, c.chunk_index, c.page, c.section, c.text, c.text_hash, c.n_tokens) for c in chunks])
        mention_rows, events, rels = [], {}, {}

        def add_rel(src, etype, tgt, doc, chunk, evidence, ts, basis, conf, method):
            if not validate_edge(self._type_of(src), etype, self._type_of(tgt)):
                self.dropped_edges += 1
                return
            eid = "REL-" + hashlib.sha1(f"{src}|{etype}|{tgt}|{doc}|{evidence}".encode()).hexdigest()[:12]
            rels.setdefault(eid, (eid, src, tgt, etype, doc, chunk, evidence, ts, basis, round(conf, 2), method))

        for ch in chunks:
            mentions = self.extractor.extract(ch.text)
            mention_rows += [(doc_id, ch.chunk_id, m.entity_id, m.surface, m.start, m.end, m.method, m.confidence) for m in mentions]
            ees = extract_events(doc_id, pub, ch.chunk_id, ch.text, mentions)
            by_sentence = defaultdict(list)
            for ee in ees:
                events.setdefault(ee.event.event_id, ee.event)
                by_sentence[ee.sentence].append(ee)
                ev = ee.event
                ts, basis = (ev.event_date, "event") if ev.event_date else ((pub, "publication") if pub else (None, "unknown"))
                for rc in extract_event_relations(ee):
                    add_rel(rc.source_id, rc.edge_type, rc.target_id, doc_id, ch.chunk_id, rc.evidence, ts, basis,
                            rc.confidence * (0.5 + ev.extraction_confidence / 2), rc.method)
            for group in by_sentence.values():
                for rc in extract_causal_links(group):
                    ev = group[0].event
                    add_rel(rc.source_id, rc.edge_type, rc.target_id, doc_id, ch.chunk_id, rc.evidence,
                            ev.event_date or pub, "event" if ev.event_date else ("publication" if pub else "unknown"), rc.confidence, rc.method)
            for sent, a, b in sentence_spans(ch.text):
                sm = [type(m)(m.surface, m.entity_id, m.entity_type, m.start - a, m.end - a, m.method, m.confidence)
                      for m in mentions if m.start >= a and m.end <= b]
                if len(sm) >= 2:
                    for rc in extract_entity_relations(sent, sm):
                        add_rel(rc.source_id, rc.edge_type, rc.target_id, doc_id, ch.chunk_id, rc.evidence, pub,
                                "publication" if pub else "unknown", rc.confidence, rc.method)
        self.db.executemany("INSERT INTO mentions(document_id,chunk_id,entity_id,surface,start,end,method,confidence) VALUES(?,?,?,?,?,?,?,?)", mention_rows)
        self.db.executemany("INSERT OR REPLACE INTO events VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            [(e.event_id, e.event_type, e.event_description, dumps(e.involved_entities), e.event_date, e.date_precision,
                              e.publication_date, e.document_id, e.chunk_id, e.supporting_text, e.polarity, e.extraction_confidence, e.method)
                             for e in events.values()])
        self.db.executemany("INSERT OR REPLACE INTO relations VALUES(?,?,?,?,?,?,?,?,?,?,?)", list(rels.values()))
        self.repo.update(doc_id, processing_status="processed", error=None)
        return {"chunks": len(chunks), "mentions": len(mention_rows), "events": len(events), "relations": len(rels)}

    # ------------------------------------------------------------------ corpus level
    def save_entities(self) -> int:
        existing = {r["entity_id"]: loads(r["aliases"], []) for r in self.db.query("SELECT entity_id, aliases FROM entities")}
        rows = []
        for e in self.extractor.resolver.export(only_used=True):
            al = sorted(set(e["aliases"]) | set(existing.get(e["entity_id"], [])))
            rows.append((e["entity_id"], e["canonical_name"], e["entity_type"], dumps(al), e.get("description", ""), e.get("method", "")))
        self.db.executemany("INSERT OR REPLACE INTO entities VALUES(?,?,?,?,?,?)", rows)
        self.db.execute("DELETE FROM entities WHERE entity_id NOT IN (SELECT DISTINCT entity_id FROM mentions)")
        return len(rows)

    def index_chunks(self, backend, store) -> dict:
        """Embed every chunk (cached for neural backends) and make the vector store mirror the chunks table."""
        rows = self.db.query("SELECT c.chunk_id, c.text, c.text_hash, c.page, c.chunk_index, c.document_id, d.document_title, "
                             "d.source_name, d.publication_date, d.document_category FROM chunks c JOIN documents d USING(document_id) "
                             "ORDER BY c.chunk_id")
        if not rows:
            sync_store(store, [], None, [], [])
            return {"chunks": 0, "newly_embedded": 0}
        texts = [r["text"] for r in rows]
        if isinstance(backend, LSABackend):
            backend.fit(texts)           # corpus-dependent model: refit + re-embed (cheap, documented)
            vecs, new = backend.embed(texts), len(texts)
        else:
            vecs, new = EmbeddingCache(self.paths.embeddings / "embedding_cache.npz").embed(backend, texts)
        metas = [{"document_id": r["document_id"], "document_title": r["document_title"], "source_name": r["source_name"],
                  "publication_date": r["publication_date"] or "", "pub_ord": date_ordinal(r["publication_date"]),
                  "category": r["document_category"] or "", "page": r["page"] or 0, "chunk_index": r["chunk_index"],
                  "text_hash": r["text_hash"]} for r in rows]
        sync_store(store, [r["chunk_id"] for r in rows], vecs, texts, metas)
        return {"chunks": len(rows), "newly_embedded": new}

    def build_topics(self) -> dict:
        docs = self.db.query("SELECT document_id FROM documents WHERE processing_status='processed'")
        texts = {}
        for d in docs:
            t = " ".join(r["text"] for r in self.db.query("SELECT text FROM chunks WHERE document_id=? ORDER BY chunk_index", (d["document_id"],)))
            texts[d["document_id"]] = t
        res = cluster_documents(texts, seed=self.settings.random_seed)
        self.db.execute("DELETE FROM topics"); self.db.execute("DELETE FROM doc_topics")
        self.db.executemany("INSERT INTO topics VALUES(?,?,?)", [(t["topic_id"], t["label"], dumps(t["keywords"])) for t in res["topics"]])
        self.db.executemany("INSERT INTO doc_topics VALUES(?,?,?)", [(d, t, 1.0) for d, t in res["assignments"].items()])
        return res

    def run(self, force: bool = False, progress=None) -> dict:
        t0 = time.perf_counter()
        sql = "SELECT document_id, document_title FROM documents WHERE extraction_status='ok'"
        if not force:
            sql += " AND processing_status != 'processed'"
        todo = self.db.query(sql)
        stats = {"processed": 0, "failed": 0, "errors": []}
        for i, d in enumerate(todo):
            try:
                self.process_document(d["document_id"])
                stats["processed"] += 1
            except Exception as exc:
                stats["failed"] += 1
                stats["errors"].append({"document_id": d["document_id"], "error": f"{type(exc).__name__}: {exc}"})
                self.repo.update(d["document_id"], processing_status="failed", error=f"{type(exc).__name__}: {exc}")
            if progress:
                progress((i + 1) / max(1, len(todo)), f"NLP: {d['document_title'][:50]}")
        stats["entities"] = self.save_entities()
        stats["dropped_invalid_edges"] = self.dropped_edges
        stats["seconds"] = round(time.perf_counter() - t0, 2)
        return stats
