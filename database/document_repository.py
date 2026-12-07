"""Document registry persistence."""
from __future__ import annotations

from datetime import datetime, timezone

from database.sqlite_manager import Database

DOC_COLUMNS = ["document_id", "document_title", "source_name", "source_type", "publication_date", "ingestion_date",
               "document_category", "author", "file_path", "document_hash", "extraction_status", "processing_status",
               "source_url", "is_synthetic", "error", "n_pages", "n_chars", "text_path"]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DocumentRepository:
    def __init__(self, db: Database):
        self.db = db

    def add(self, doc: dict) -> None:
        row = {c: doc.get(c) for c in DOC_COLUMNS}
        row["ingestion_date"] = row["ingestion_date"] or now_iso()
        row["extraction_status"] = row["extraction_status"] or "pending"
        row["processing_status"] = row["processing_status"] or "pending"
        cols = ",".join(DOC_COLUMNS)
        qs = ",".join("?" * len(DOC_COLUMNS))
        self.db.execute(f"INSERT OR REPLACE INTO documents({cols}) VALUES({qs})", [row[c] for c in DOC_COLUMNS])

    def get(self, document_id: str) -> dict | None:
        return self.db.query_one("SELECT * FROM documents WHERE document_id=?", (document_id,))

    def find_by_hash(self, document_hash: str) -> dict | None:
        return self.db.query_one("SELECT * FROM documents WHERE document_hash=?", (document_hash,))

    def update(self, document_id: str, **fields) -> None:
        if not fields:
            return
        sets = ",".join(f"{k}=?" for k in fields)
        self.db.execute(f"UPDATE documents SET {sets} WHERE document_id=?", [*fields.values(), document_id])

    def list(self, category: str | None = None, date_from: str | None = None, date_to: str | None = None,
             status: str | None = None, text: str | None = None) -> list[dict]:
        sql, p = "SELECT * FROM documents WHERE 1=1", []
        if category:
            sql += " AND document_category=?"; p.append(category)
        if date_from:
            sql += " AND publication_date>=?"; p.append(date_from)
        if date_to:
            sql += " AND publication_date<=?"; p.append(date_to)
        if status:
            sql += " AND processing_status=?"; p.append(status)
        if text:
            sql += (" AND (document_title LIKE ? OR document_id IN "
                    "(SELECT document_id FROM chunks WHERE text LIKE ?))")
            p += [f"%{text}%", f"%{text}%"]
        sql += " ORDER BY publication_date, document_id"
        return self.db.query(sql, p)

    def categories(self) -> list[str]:
        return [r["document_category"] for r in self.db.query(
            "SELECT DISTINCT document_category FROM documents WHERE document_category IS NOT NULL ORDER BY 1")]

    def delete(self, document_id: str) -> None:
        for t in ("chunks", "mentions", "events", "relations", "doc_topics"):
            self.db.execute(f"DELETE FROM {t} WHERE document_id=?", (document_id,))
        self.db.execute("DELETE FROM documents WHERE document_id=?", (document_id,))

    def clear_derived(self, document_id: str) -> None:
        for t in ("chunks", "mentions", "events", "relations", "doc_topics"):
            self.db.execute(f"DELETE FROM {t} WHERE document_id=?", (document_id,))

    def errors(self) -> list[dict]:
        return self.db.query("SELECT document_id, document_title, extraction_status, processing_status, error "
                             "FROM documents WHERE error IS NOT NULL AND error != ''")
