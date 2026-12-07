"""Hypothesis persistence + investigator decisions."""
from __future__ import annotations

from database.document_repository import now_iso
from database.sqlite_manager import Database, dumps, loads

VALID_STATUS = ("new", "accepted", "rejected", "inconclusive")


class HypothesisRepository:
    def __init__(self, db: Database):
        self.db = db

    def save(self, hyp: dict) -> None:
        """Insert or refresh a hypothesis, preserving any investigator decision/notes already recorded."""
        existing = self.db.query_one("SELECT status, notes FROM hypotheses WHERE hypothesis_id=?", (hyp["hypothesis_id"],))
        status = existing["status"] if existing else "new"
        notes = existing["notes"] if existing else ""
        self.db.execute(
            "INSERT OR REPLACE INTO hypotheses(hypothesis_id, created_at, title, payload, evidence_strength, status, notes) "
            "VALUES(?,?,?,?,?,?,?)",
            (hyp["hypothesis_id"], now_iso(), hyp.get("title", ""), dumps(hyp), hyp.get("evidence_strength", 0.0), status, notes))

    def list(self, status: str | None = None) -> list[dict]:
        rows = self.db.query("SELECT * FROM hypotheses" + (" WHERE status=?" if status else "") +
                             " ORDER BY evidence_strength DESC", (status,) if status else ())
        out = []
        for r in rows:
            h = loads(r["payload"], {})
            h.update(status=r["status"], notes=r["notes"], evidence_strength=r["evidence_strength"])
            out.append(h)
        return out

    def get(self, hypothesis_id: str) -> dict | None:
        return next((h for h in self.list() if h["hypothesis_id"] == hypothesis_id), None)

    def set_status(self, hypothesis_id: str, status: str, notes: str | None = None) -> None:
        if status not in VALID_STATUS:
            raise ValueError(f"status must be one of {VALID_STATUS}")
        self.db.execute("UPDATE hypotheses SET status=? WHERE hypothesis_id=?", (status, hypothesis_id))
        if notes is not None:
            self.db.execute("UPDATE hypotheses SET notes=? WHERE hypothesis_id=?", (notes, hypothesis_id))

    def delete_all_unreviewed(self) -> None:
        self.db.execute("DELETE FROM hypotheses WHERE status='new'")
