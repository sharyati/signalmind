"""Transparent Okapi BM25 over chunks (k1=1.5, b=0.75) with light stemming and a small, documented domain synonym
expansion so 'fab capacity' also finds 'wafer production' / 'foundry expansion'. Expanded terms carry weight 0.4."""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

from database.sqlite_manager import Database
from retrieval.vector_store import _predicate, date_ordinal

STOP = set("a an the of to in on for and or is are was were be been by with as at from that this it its which who what when where how why "
           "do does did has have had will would could should can may might not no than then into over under about after before between their "
           "there these those such also more most other some any all each both i you we they he she them our your his her but if so show me "
           "tell give list find documents document reports reported report".split())
SYNONYMS = [
    ["semiconductor", "chip", "microcontroller", "mcu", "wafer", "foundry"],
    ["fab", "foundry", "wafer", "fabrication", "capacity", "utilization", "production"],
    ["shortage", "scarcity", "constraint", "tight", "undersupply", "scarce", "allocation"],
    ["shipping", "freight", "port", "container", "vessel", "congestion", "logistics"],
    ["delay", "backlog", "lead", "late", "behind"],
    ["price", "cost", "surcharge", "pricing", "expensive"],
    ["export", "licence", "license", "restriction", "control", "sanction", "tariff"],
    ["automotive", "automaker", "carmaker", "vehicle", "car"],
    ["expansion", "investment", "invest", "groundbreaking", "ramp"],
]
_SUFFIXES = ("ations", "ation", "ings", "ing", "edly", "ed", "ies", "es", "s")


def stem(w: str) -> str:
    for suf in _SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def tokenize(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 1]


_SYN = [[stem(t) for t in g] for g in SYNONYMS]


def expand_query(tokens: list[str], weight: float = 0.4) -> dict[str, float]:
    w = {t: 1.0 for t in tokens}
    for g in _SYN:
        if any(t in g for t in tokens):
            for s in g:
                w.setdefault(s, weight)
    return w


class BM25Retriever:
    def __init__(self, db: Database, k1: float = 1.5, b: float = 0.75):
        self.db, self.k1, self.b = db, k1, b
        self._sig = None
        self.rows: list[dict] = []
        self.tf: list[Counter] = []
        self.df: Counter = Counter()
        self.dl: list[int] = []
        self.avgdl = 1.0

    def _ensure(self):
        rows = self.db.query("SELECT c.chunk_id, c.text, c.text_hash, c.document_id, d.document_title, d.source_name, d.publication_date, "
                             "d.document_category, c.page FROM chunks c JOIN documents d USING(document_id) ORDER BY c.chunk_id")
        sig = hashlib.md5("".join(r["chunk_id"] + r["text_hash"] for r in rows).encode()).hexdigest()
        if sig == self._sig:
            return
        self._sig, self.rows = sig, rows
        toks = [tokenize(r["text"]) for r in rows]
        self.tf = [Counter(t) for t in toks]
        self.dl = [len(t) for t in toks]
        self.avgdl = (sum(self.dl) / len(self.dl)) if self.dl else 1.0
        self.df = Counter()
        for c in self.tf:
            self.df.update(c.keys())

    def idf(self, t: str) -> float:
        n = len(self.rows)
        return math.log(1 + (n - self.df.get(t, 0) + 0.5) / (self.df.get(t, 0) + 0.5))

    def search(self, query: str, k: int = 10, filters: dict | None = None, expand: bool = True) -> list[dict]:
        self._ensure()
        toks = tokenize(query)
        if not toks or not self.rows:
            return []
        weights = expand_query(toks) if expand else {t: 1.0 for t in toks}
        ok = _predicate(filters)
        scored = []
        for i, r in enumerate(self.rows):
            meta = {"document_id": r["document_id"], "category": r["document_category"], "pub_ord": date_ordinal(r["publication_date"])}
            if filters and not ok(meta):
                continue
            s = 0.0
            for t, w in weights.items():
                f = self.tf[i].get(t, 0)
                if f:
                    s += w * self.idf(t) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avgdl))
            if s > 0:
                scored.append((s, i))
        scored.sort(reverse=True)
        return [{"chunk_id": self.rows[i]["chunk_id"], "score": s, "text": self.rows[i]["text"],
                 "meta": {"document_id": self.rows[i]["document_id"], "document_title": self.rows[i]["document_title"],
                          "source_name": self.rows[i]["source_name"], "publication_date": self.rows[i]["publication_date"] or "",
                          "page": self.rows[i]["page"] or 0}} for s, i in scored[:k]]
