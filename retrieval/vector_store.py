"""Persistent vector stores: ChromaDB (preferred) or a NumPy/npz fallback with identical behaviour.
Scores are cosine similarities in [-1, 1] (vectors are L2-normalised)."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np


def date_ordinal(iso: str | None) -> int:
    try:
        return date.fromisoformat(str(iso)[:10]).toordinal()
    except (ValueError, TypeError):
        return 0


def _predicate(filters: dict | None):
    f = filters or {}
    lo = date_ordinal(f["date_from"]) if f.get("date_from") else None
    hi = date_ordinal(f["date_to"]) if f.get("date_to") else None
    cat, docs = f.get("category"), set(f.get("doc_ids") or [])

    def ok(m: dict) -> bool:
        if cat and m.get("category") != cat:
            return False
        if docs and m.get("document_id") not in docs:
            return False
        o = m.get("pub_ord", 0)
        if lo is not None and (o == 0 or o < lo):
            return False
        if hi is not None and (o == 0 or o > hi):
            return False
        return True
    return ok


class NumpyVectorStore:
    kind = "numpy-fallback"

    def __init__(self, path: Path):
        self.path = Path(path)
        self.ids: list[str] = []
        self.vecs = np.zeros((0, 1), "float32")
        self.docs: list[str] = []
        self.metas: list[dict] = []
        if self.path.exists():
            try:
                z = np.load(self.path, allow_pickle=False)
                self.ids, self.vecs = z["ids"].tolist(), z["vecs"].astype("float32")
                self.docs = z["docs"].tolist()
                self.metas = [json.loads(m) for m in z["metas"].tolist()]
            except Exception:
                self.ids, self.docs, self.metas = [], [], []

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.path, ids=np.array(self.ids, dtype=str), vecs=self.vecs, docs=np.array(self.docs, dtype=str),
                            metas=np.array([json.dumps(m) for m in self.metas], dtype=str))

    def count(self) -> int:
        return len(self.ids)

    def all_ids(self) -> list[str]:
        return list(self.ids)

    def upsert(self, ids, vecs, docs, metas):
        pos = {i: n for n, i in enumerate(self.ids)}
        vecs = np.asarray(vecs, "float32")
        if not self.ids:
            self.vecs = np.zeros((0, vecs.shape[1]), "float32")
        for i, v, d, m in zip(ids, vecs, docs, metas):
            if i in pos:
                self.vecs[pos[i]] = v; self.docs[pos[i]] = d; self.metas[pos[i]] = m
            else:
                self.ids.append(i); self.docs.append(d); self.metas.append(m)
                self.vecs = np.vstack([self.vecs, v[None, :]])
                pos[i] = len(self.ids) - 1
        self._save()

    def delete_ids(self, ids):
        drop = set(ids)
        keep = [n for n, i in enumerate(self.ids) if i not in drop]
        self.ids = [self.ids[n] for n in keep]; self.docs = [self.docs[n] for n in keep]
        self.metas = [self.metas[n] for n in keep]; self.vecs = self.vecs[keep] if keep else np.zeros((0, self.vecs.shape[1] if self.vecs.ndim == 2 else 1), "float32")
        self._save()

    def reset(self):
        self.ids, self.docs, self.metas, self.vecs = [], [], [], np.zeros((0, 1), "float32")
        self._save()

    def query(self, vec, k: int = 10, filters: dict | None = None) -> list[dict]:
        if not self.ids:
            return []
        ok = _predicate(filters)
        mask = np.array([ok(m) for m in self.metas])
        if not mask.any():
            return []
        sims = self.vecs @ np.asarray(vec, "float32").ravel()
        sims = np.where(mask, sims, -np.inf)
        order = np.argsort(-sims)[:k]
        return [{"chunk_id": self.ids[i], "score": float(sims[i]), "text": self.docs[i], "meta": self.metas[i]}
                for i in order if np.isfinite(sims[i])]

    def get_vectors(self):
        return list(self.ids), self.vecs.copy(), list(self.metas)


class ChromaVectorStore:
    kind = "chromadb"

    def __init__(self, directory: Path):
        import chromadb  # raises ImportError when missing
        Path(directory).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(directory))
        self.col = self.client.get_or_create_collection("signalmind_chunks", metadata={"hnsw:space": "cosine"})

    @staticmethod
    def _clean(m: dict) -> dict:
        return {k: ("" if v is None else v) for k, v in m.items()}

    def count(self) -> int:
        return self.col.count()

    def all_ids(self) -> list[str]:
        return self.col.get(include=[])["ids"]

    def upsert(self, ids, vecs, docs, metas):
        for s in range(0, len(ids), 500):
            self.col.upsert(ids=list(ids[s:s + 500]), embeddings=np.asarray(vecs[s:s + 500]).tolist(),
                            documents=list(docs[s:s + 500]), metadatas=[self._clean(m) for m in metas[s:s + 500]])

    def delete_ids(self, ids):
        if ids:
            self.col.delete(ids=list(ids))

    def reset(self):
        self.client.delete_collection("signalmind_chunks")
        self.col = self.client.get_or_create_collection("signalmind_chunks", metadata={"hnsw:space": "cosine"})

    @staticmethod
    def _where(filters):
        f, cl = filters or {}, []
        if f.get("category"):
            cl.append({"category": f["category"]})
        if f.get("doc_ids"):
            cl.append({"document_id": {"$in": list(f["doc_ids"])}})
        if f.get("date_from"):
            cl.append({"pub_ord": {"$gte": max(1, date_ordinal(f["date_from"]))}})
        if f.get("date_to"):
            cl.append({"pub_ord": {"$lte": date_ordinal(f["date_to"])}})
        return None if not cl else (cl[0] if len(cl) == 1 else {"$and": cl})

    def query(self, vec, k: int = 10, filters: dict | None = None) -> list[dict]:
        n = self.count()
        if n == 0:
            return []
        res = self.col.query(query_embeddings=[np.asarray(vec).ravel().tolist()], n_results=min(k, n), where=self._where(filters))
        out = []
        for i, cid in enumerate(res["ids"][0]):
            out.append({"chunk_id": cid, "score": float(1.0 - res["distances"][0][i]), "text": res["documents"][0][i],
                        "meta": res["metadatas"][0][i]})
        return out

    def get_vectors(self):
        r = self.col.get(include=["embeddings", "metadatas"])
        return list(r["ids"]), np.asarray(r["embeddings"], "float32"), list(r["metadatas"])


def open_store(settings, paths):
    """auto: ChromaDB when it imports and works, else the NumPy fallback (reported in the UI and reports)."""
    if settings.vector_backend in ("auto", "chroma"):
        try:
            return ChromaVectorStore(paths.chroma_dir)
        except Exception as exc:
            if settings.vector_backend == "chroma":
                raise RuntimeError(f"ChromaDB unavailable: {exc}") from exc
    return NumpyVectorStore(paths.numpy_store)


def sync_store(store, ids, vecs, texts, metas):
    """Make the store exactly mirror (ids, vecs): remove stale chunks, upsert the rest."""
    stale = set(store.all_ids()) - set(ids)
    if stale:
        store.delete_ids(list(stale))
    if ids:
        store.upsert(ids, vecs, texts, metas)
