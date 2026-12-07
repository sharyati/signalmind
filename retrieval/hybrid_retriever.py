"""Mode 2 fusion. Ranking method: weighted Reciprocal Rank Fusion (Cormack et al., 2009):
    score(chunk) = sum_over_rankers  weight_r / (rrf_k + rank_r(chunk))      (rank starts at 1, rrf_k = 60)
RRF needs no score normalisation, which matters because cosine similarities (about 0-1) and BM25 scores (unbounded)
live on different scales. Per-ranker raw scores are kept in `scores` for transparency."""
from __future__ import annotations

import re


def rrf_fuse(rankings: dict[str, list[dict]], weights: dict[str, float] | None = None, rrf_k: int = 60) -> list[dict]:
    weights = weights or {}
    fused: dict[str, dict] = {}
    for name, hits in rankings.items():
        w = weights.get(name, 1.0)
        for rank, h in enumerate(hits, start=1):
            e = fused.setdefault(h["chunk_id"], {"chunk_id": h["chunk_id"], "text": h.get("text", ""), "meta": h.get("meta", {}),
                                                 "score": 0.0, "scores": {}, "found_by": []})
            e["score"] += w / (rrf_k + rank)
            e["scores"][name] = h["score"]
            e["found_by"].append(name)
            if not e["text"] and h.get("text"):
                e["text"] = h["text"]
            if not e["meta"] and h.get("meta"):
                e["meta"] = h["meta"]
    return sorted(fused.values(), key=lambda x: -x["score"])


def _shingles(text: str, n: int = 4) -> set:
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def dedupe_chunks(chunks: list[dict], threshold: float = 0.65) -> list[dict]:
    """Drop chunks whose 4-word-shingle Jaccard similarity to an already-kept (higher-ranked) chunk is >= threshold.
    Syndicated copies therefore appear once; the dropped copies are listed in `duplicates` of the survivor."""
    kept: list[dict] = []
    sh: list[set] = []
    for c in chunks:
        s = _shingles(c["text"])
        match = None
        for i, ks in enumerate(sh):
            inter = len(s & ks)
            if inter and inter / len(s | ks) >= threshold:
                match = i
                break
        if match is None:
            c.setdefault("duplicates", [])
            kept.append(c); sh.append(s)
        else:
            kept[match]["duplicates"].append(c["chunk_id"])
    return kept
