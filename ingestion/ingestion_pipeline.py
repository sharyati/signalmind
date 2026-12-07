"""Ingestion: register -> extract text/metadata -> store processed text. Never raises for a single bad file."""
from __future__ import annotations

import json
import uuid
from pathlib import Path

from config import Paths
from database.document_repository import DocumentRepository
from database.sqlite_manager import Database
from ingestion.csv_loader import load_csv
from ingestion.document_registry import SUPPORTED, register_file
from ingestion.html_loader import load_html
from ingestion.pdf_loader import load_pdf
from ingestion.text_loader import load_text
from nlp.date_utils import parse_date_string

LOADERS = {"pdf": load_pdf, "text": load_text, "markdown": load_text, "csv": load_csv, "html": load_html}


class IngestionPipeline:
    def __init__(self, db: Database, paths: Paths):
        self.db, self.paths = db, paths
        self.repo = DocumentRepository(db)

    def ingest_file(self, path: str | Path, overrides: dict | None = None, force: bool = False) -> dict:
        path = Path(path)
        try:
            row, is_new = register_file(self.repo, self.paths, path, overrides)
        except Exception as exc:
            return {"status": "failed", "document_id": None, "file": path.name, "message": str(exc)}
        if not is_new and not force:
            return {"status": "duplicate", "document_id": row["document_id"], "file": path.name,
                    "message": f"Already ingested as {row['document_id']} (identical file hash); skipped."}
        doc_id = row["document_id"]
        try:
            raw = LOADERS[row["source_type"]](Path(row["file_path"]))
            meta = dict(raw["meta"])
            text = "\n\n".join(raw["pages"])
            if not text.strip():
                self.repo.update(doc_id, extraction_status="no_text", processing_status="skipped",
                                 error="No extractable text (scanned PDF? OCR is not included).")
                return {"status": "failed", "document_id": doc_id, "file": path.name, "message": "No extractable text."}
            merged = {**{k: v for k, v in meta.items() if v}, **{k: v for k, v in (overrides or {}).items() if v not in (None, "")}}
            if merged.get("publication_date"):
                merged["publication_date"] = parse_date_string(str(merged["publication_date"]))
            processed = self.paths.processed / f"{doc_id}.json"
            self.paths.processed.mkdir(parents=True, exist_ok=True)
            processed.write_text(json.dumps({"pages": raw["pages"], "meta": merged}, ensure_ascii=False))
            upd = {k: merged[k] for k in ("document_title", "source_name", "publication_date", "author", "source_url",
                                          "document_category", "is_synthetic") if merged.get(k) not in (None, "")}
            if "source_type" in (overrides or {}):
                upd["source_type"] = overrides["source_type"]
            self.repo.update(doc_id, **upd, extraction_status="ok", processing_status="pending", error=None,
                             n_pages=len(raw["pages"]), n_chars=len(text), text_path=str(processed))
            return {"status": "ingested", "document_id": doc_id, "file": path.name, "message": "ok",
                    "has_date": bool(merged.get("publication_date"))}
        except Exception as exc:  # corrupted file, encoding problem, missing PyMuPDF ...
            self.repo.update(doc_id, extraction_status="failed", processing_status="skipped", error=f"{type(exc).__name__}: {exc}")
            return {"status": "failed", "document_id": doc_id, "file": path.name, "message": str(exc)}

    def ingest_directory(self, directory: str | Path, recursive: bool = True, limit: int | None = None) -> list[dict]:
        d = Path(directory)
        files = sorted(p for p in (d.rglob("*") if recursive else d.glob("*")) if p.suffix.lower() in SUPPORTED and p.is_file())
        if limit:
            files = files[:limit]
        return [self.ingest_file(p) for p in files]

    def ingest_pasted_text(self, text: str, title: str, meta: dict | None = None) -> dict:
        """Manually pasted research text is saved as a .txt original in uploads/ and ingested like any file."""
        self.paths.uploads.mkdir(parents=True, exist_ok=True)
        tmp = self.paths.uploads / f"pasted_{uuid.uuid4().hex[:8]}.txt"
        tmp.write_text(text, encoding="utf-8")
        ov = {"document_title": title or "Pasted text", "source_name": (meta or {}).get("source_name") or "Manual paste",
              **{k: v for k, v in (meta or {}).items() if k != "source_name"}}
        res = self.ingest_file(tmp, overrides=ov)
        if res["status"] == "duplicate":
            tmp.unlink(missing_ok=True)
        return res

    def delete_document(self, document_id: str) -> None:
        row = self.repo.get(document_id)
        if not row:
            return
        for key in ("file_path", "text_path"):
            p = row.get(key)
            if p and Path(p).exists() and Path(p).resolve().parent in (self.paths.uploads.resolve(), self.paths.processed.resolve()):
                Path(p).unlink(missing_ok=True)
        self.repo.delete(document_id)

    def mark_for_reprocessing(self, document_ids: list[str]) -> None:
        for d in document_ids:
            self.repo.update(d, processing_status="pending")
            self.repo.clear_derived(d)
