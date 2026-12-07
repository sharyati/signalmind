"""Read access to entities / mentions / events persisted in SQLite."""
from __future__ import annotations

from database.sqlite_manager import Database, loads


class EntityStore:
    def __init__(self, db: Database):
        self.db = db

    def get(self, entity_id: str) -> dict | None:
        r = self.db.query_one("SELECT * FROM entities WHERE entity_id=?", (entity_id,))
        if r:
            r["aliases"] = loads(r["aliases"], [])
        return r

    def all(self, entity_type: str | None = None) -> list[dict]:
        rows = self.db.query("SELECT * FROM entities" + (" WHERE entity_type=?" if entity_type else "") + " ORDER BY canonical_name",
                             (entity_type,) if entity_type else ())
        for r in rows:
            r["aliases"] = loads(r["aliases"], [])
        return rows

    def search(self, text: str, limit: int = 25) -> list[dict]:
        t = text.lower().strip()
        return [e for e in self.all() if t in e["canonical_name"].lower() or any(t in a.lower() for a in e["aliases"])][:limit]

    def find_in_text(self, text: str) -> list[str]:
        """Entity ids whose canonical name/alias appears in `text` (used to link a question to graph nodes)."""
        from nlp.entity_extraction import EntityExtractor
        ex = EntityExtractor(use_spacy=False)
        ids = {m.entity_id for m in ex.extract(text) if m.entity_id}
        low = text.lower()
        for e in self.all():
            if e["entity_id"] in ids:
                continue
            if any(len(a) > 3 and a.lower() in low for a in e["aliases"]):
                ids.add(e["entity_id"])
        known = {e["entity_id"] for e in self.all()}
        return sorted(i for i in ids if i in known)

    def doc_frequency(self) -> dict[str, int]:
        return {r["entity_id"]: r["n"] for r in self.db.query(
            "SELECT entity_id, COUNT(DISTINCT document_id) n FROM mentions GROUP BY entity_id")}

    def mention_counts(self) -> dict[str, int]:
        return {r["entity_id"]: r["n"] for r in self.db.query("SELECT entity_id, COUNT(*) n FROM mentions GROUP BY entity_id")}

    def event_frequency(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in self.db.query("SELECT involved_entities FROM events"):
            for e in loads(r["involved_entities"], []):
                out[e] = out.get(e, 0) + 1
        return out
