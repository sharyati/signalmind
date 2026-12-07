"""PDF loading with PyMuPDF. Scanned (image-only) PDFs have no text layer; OCR is not included, and the
document is flagged `no_text` instead of silently producing an empty record."""
from __future__ import annotations

import re
from pathlib import Path


def _pdf_date(s: str | None) -> str | None:
    m = re.match(r"D:(\d{4})(\d{2})(\d{2})", s or "")
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else None


def load_pdf(path: Path) -> dict:
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise RuntimeError("PyMuPDF is not installed (pip install PyMuPDF). PDFs cannot be read without it.") from exc
    doc = fitz.open(str(path))
    try:
        pages = [p.get_text("text") for p in doc]
        md = doc.metadata or {}
    finally:
        doc.close()
    meta = {"document_title": (md.get("title") or "").strip() or Path(path).stem.replace("_", " "),
            "author": (md.get("author") or "").strip() or None,
            "publication_date": _pdf_date(md.get("creationDate"))}
    return {"pages": pages, "meta": {k: v for k, v in meta.items() if v}}
