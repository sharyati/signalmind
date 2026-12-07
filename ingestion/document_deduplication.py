"""Duplicate handling: exact (file hash) is done by the registry; near-duplicates (syndicated copies) are found here."""
from __future__ import annotations

import hashlib
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def file_hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def content_hash(text: str) -> str:
    return hashlib.sha256(re.sub(r"\W+", " ", text.lower()).strip().encode()).hexdigest()


def near_duplicate_groups(texts: dict[str, str], threshold: float = 0.85) -> list[list[str]]:
    """Group documents whose TF-IDF cosine similarity >= threshold (connected components). Singletons omitted."""
    ids = list(texts)
    if len(ids) < 2:
        return []
    X = TfidfVectorizer(sublinear_tf=True, stop_words="english").fit_transform([texts[i] for i in ids])
    S = cosine_similarity(X)
    parent = list(range(len(ids)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a

    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if S[i, j] >= threshold:
                parent[find(i)] = find(j)
    groups: dict[int, list[str]] = {}
    for i, d in enumerate(ids):
        groups.setdefault(find(i), []).append(d)
    return [g for g in groups.values() if len(g) > 1]


def representative_map(groups: list[list[str]], pub_dates: dict[str, str | None]) -> dict[str, str]:
    """doc_id -> representative doc_id (earliest published, then lexicographic) for every doc in a group."""
    rep = {}
    for g in groups:
        best = sorted(g, key=lambda d: (pub_dates.get(d) or "9999", d))[0]
        for d in g:
            rep[d] = best
    return rep
