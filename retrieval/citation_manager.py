"""Citations are only ever built from stored chunks, and can be re-validated against the database.
A citation that does not correspond to a real chunk (or whose excerpt is not literally in it) is rejected."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from database.sqlite_manager import Database
from nlp.text_cleaning import normalize_for_match, split_sentences

_STOP = set("the a an of to in on for and or is are was were be by with as at from that this it its which what who when where how why "
            "do does did has have had will would could should can may might not no than then into over about after before between "
            "their there these those such also more most other some any all each both".split())


def content_tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP and len(w) > 2]


def best_excerpt(text: str, query: str, max_sentences: int = 2) -> str:
    """Most query-relevant sentence(s) of a chunk (literal substring of the chunk, so it validates)."""
    sents = split_sentences(text)
    q = set(content_tokens(query))
    if not sents:
        return text[:300]
    scored = sorted(range(len(sents)), key=lambda i: (-len(q & set(content_tokens(sents[i]))), i))
    pick = sorted(scored[:max_sentences])
    return " ".join(sents[i] for i in pick)


@dataclass
class Citation:
    label: str
    chunk_id: str
    document_id: str
    document_title: str
    source_name: str
    publication_date: str | None
    page: int | None
    source_url: str | None
    excerpt: str

    def to_dict(self) -> dict:
        return asdict(self)


class CitationManager:
    def __init__(self, db: Database):
        self.db = db

    def build(self, label: str, chunk_id: str, excerpt: str | None = None, query: str = "") -> Citation | None:
        r = self.db.query_one("SELECT c.chunk_id, c.document_id, c.page, c.text, d.document_title, d.source_name, d.publication_date, d.source_url "
                              "FROM chunks c JOIN documents d USING(document_id) WHERE c.chunk_id=?", (chunk_id,))
        if not r:
            return None
        ex = excerpt or best_excerpt(r["text"], query)
        return Citation(label, r["chunk_id"], r["document_id"], r["document_title"], r["source_name"], r["publication_date"],
                        r["page"], r["source_url"], ex)

    def is_valid(self, c: Citation) -> bool:
        r = self.db.query_one("SELECT text, document_id FROM chunks WHERE chunk_id=?", (c.chunk_id,))
        if not r or r["document_id"] != c.document_id:
            return False
        return normalize_for_match(c.excerpt) in normalize_for_match(r["text"])

    @staticmethod
    def markers(text: str) -> list[str]:
        return re.findall(r"\[(C\d+)\]", text)

    def audit(self, answer_text: str, evidence: dict[str, Citation]) -> dict:
        used = self.markers(answer_text)
        return {"used": sorted(set(used)), "unknown": sorted({m for m in used if m not in evidence}),
                "invalid": sorted({m for m in used if m in evidence and not self.is_valid(evidence[m])})}
