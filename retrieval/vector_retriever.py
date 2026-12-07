"""Mode 1: semantic (embedding) retrieval."""
from __future__ import annotations

import numpy as np


class VectorRetriever:
    def __init__(self, backend, store):
        self.backend, self.store = backend, store

    def search(self, query: str, k: int = 10, filters: dict | None = None) -> list[dict]:
        if self.store.count() == 0 or not getattr(self.backend, "ready", True):
            return []
        v = self.backend.embed([query])[0]
        return [{"chunk_id": h["chunk_id"], "score": h["score"], "text": h["text"], "meta": h["meta"]}
                for h in self.store.query(v, k, filters)]

    def similar_documents(self, document_id: str, k: int = 5) -> list[dict]:
        """Documents whose mean chunk embedding is closest to this document's (related-document discovery)."""
        ids, vecs, metas = self.store.get_vectors()
        if not len(ids):
            return []
        by_doc: dict[str, list[int]] = {}
        for i, m in enumerate(metas):
            by_doc.setdefault(m["document_id"], []).append(i)
        if document_id not in by_doc:
            return []
        means = {d: vecs[ix].mean(axis=0) for d, ix in by_doc.items()}
        means = {d: v / (np.linalg.norm(v) + 1e-12) for d, v in means.items()}
        q = means[document_id]
        sims = sorted(((float(v @ q), d) for d, v in means.items() if d != document_id), reverse=True)[:k]
        return [{"document_id": d, "similarity": s, "title": metas[by_doc[d][0]]["document_title"]} for s, d in sims]
