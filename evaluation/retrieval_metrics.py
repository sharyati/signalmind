"""Deterministic retrieval metrics at document level. Retrieved chunks are mapped to documents (first-appearance order);
syndicated copies are mapped to their original so a copy is not counted as a miss or as noise."""
from __future__ import annotations


def ranked_docs(chunks: list[dict], to_canonical: dict[str, str]) -> list[str]:
    seen, out = set(), []
    for c in chunks:
        d = to_canonical.get(c["meta"]["document_id"], c["meta"]["document_id"])
        if d not in seen:
            seen.add(d); out.append(d)
    return out


def precision_at_k(docs: list[str], relevant: set[str], k: int) -> float:
    top = docs[:k]
    return sum(d in relevant for d in top) / len(top) if top else 0.0


def recall_at_k(docs: list[str], relevant: set[str], k: int) -> float:
    return len(set(docs[:k]) & relevant) / len(relevant) if relevant else float("nan")


def reciprocal_rank(docs: list[str], relevant: set[str]) -> float:
    for i, d in enumerate(docs, 1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def document_coverage(chunks: list[dict], relevant: set[str], to_canonical: dict[str, str], k: int) -> float:
    """Share of expected documents that appear anywhere in the top-k CHUNKS."""
    got = {to_canonical.get(c["meta"]["document_id"], c["meta"]["document_id"]) for c in chunks[:k]}
    return len(got & relevant) / len(relevant) if relevant else float("nan")


def evidence_coverage(chunks: list[dict], phrases: list[str], k: int) -> float:
    """Share of expected evidence phrases found (case-insensitive substring) in the top-k chunk texts."""
    if not phrases:
        return float("nan")
    blob = " ".join(c["text"].lower() for c in chunks[:k])
    return sum(p.lower() in blob for p in phrases) / len(phrases)
