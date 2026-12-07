"""Embedding backends.

  * SentenceTransformerBackend - all-MiniLM-L6-v2 by default (semantic; needs `sentence-transformers`).
  * LSABackend                 - TF-IDF + truncated SVD ("latent semantic analysis"). Pure scikit-learn fallback that
                                 works offline with no model download. It is lexical-semantic, NOT a neural model,
                                 and every report states which backend produced its numbers.
Vectors are L2-normalised so cosine similarity == dot product."""
from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np


def _l2(a: np.ndarray) -> np.ndarray:
    return (a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)).astype("float32")


class LSABackend:
    kind = "lsa"

    def __init__(self, path: Path | None = None, dim: int = 128, seed: int = 42):
        self.path, self.dim, self.seed = path, dim, seed
        self.vec = None
        self.svd = None
        if path and Path(path).exists():
            try:
                with open(path, "rb") as f:
                    self.vec, self.svd = pickle.load(f)
            except Exception:
                self.vec = self.svd = None

    @property
    def name(self) -> str:
        return "lsa-tfidf-svd (fallback)"

    @property
    def ready(self) -> bool:
        return self.vec is not None

    def fit(self, texts: list[str]) -> "LSABackend":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(sublinear_tf=True, stop_words="english", ngram_range=(1, 2), min_df=1, max_features=30000,
                                   token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9-]+\b")
        X = self.vec.fit_transform(texts)
        n_comp = max(2, min(self.dim, X.shape[0] - 1, X.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=n_comp, random_state=self.seed).fit(X)
        if self.path:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "wb") as f:
                pickle.dump((self.vec, self.svd), f)
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        if not self.ready:
            raise RuntimeError("LSA backend is not fitted yet - run the pipeline first.")
        return _l2(self.svd.transform(self.vec.transform(texts)))


class SentenceTransformerBackend:
    kind = "sentence-transformers"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # raises ImportError if missing
        device = "cpu"
        try:
            import torch
            if torch.backends.mps.is_available():
                device = "mps"
        except Exception:
            pass
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.ready = True

    @property
    def name(self) -> str:
        return self.model_name

    def fit(self, texts):  # no-op: pretrained
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        return _l2(self.model.encode(list(texts), batch_size=32, show_progress_bar=False, convert_to_numpy=True))


def get_backend(settings, paths):
    """auto: sentence-transformers if installed AND its model loads (needs one-time download); else LSA fallback."""
    want = settings.embedding_backend
    if want in ("auto", "sentence-transformers"):
        try:
            return SentenceTransformerBackend(settings.embedding_model)
        except Exception as exc:  # ImportError, offline model download failure, ...
            if want == "sentence-transformers":
                raise RuntimeError(f"sentence-transformers backend unavailable: {exc}") from exc
    return LSABackend(paths.embeddings / "lsa_model.pkl", seed=settings.random_seed)


class EmbeddingCache:
    """Persistent text-hash -> vector cache so unchanged chunks are never re-embedded (neural backends)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.vecs: dict[str, np.ndarray] = {}
        if self.path.exists():
            try:
                z = np.load(self.path, allow_pickle=False)
                self.vecs = dict(zip(z["keys"].tolist(), z["vecs"]))
            except Exception:
                self.vecs = {}

    def embed(self, backend, texts: list[str]) -> tuple[np.ndarray, int]:
        keys = [hashlib.sha1(t.encode("utf-8")).hexdigest() for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in self.vecs]
        if missing:
            new = backend.embed([texts[i] for i in missing])
            for i, v in zip(missing, new):
                self.vecs[keys[i]] = v
            self.save()
        return np.vstack([self.vecs[k] for k in keys]) if keys else np.zeros((0, 1), "float32"), len(missing)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.vecs:
            np.savez_compressed(self.path, keys=np.array(list(self.vecs)), vecs=np.vstack(list(self.vecs.values())))
