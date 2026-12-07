"""Registers files: hash, preserve the original under data/uploads, create the registry row."""
from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

from config import Paths
from database.document_repository import DocumentRepository

EXT_TYPE = {".pdf": "pdf", ".txt": "text", ".md": "markdown", ".markdown": "markdown", ".csv": "csv",
            ".html": "html", ".htm": "html"}
SUPPORTED = tuple(EXT_TYPE)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def register_file(repo: DocumentRepository, paths: Paths, src: Path, overrides: dict | None = None,
                  preserve_original: bool = True) -> tuple[dict, bool]:
    """Returns (row, is_new). A file whose SHA-256 is already registered is NOT registered again."""
    src = Path(src)
    ext = src.suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {', '.join(SUPPORTED)}")
    digest = file_sha256(src)
    existing = repo.find_by_hash(digest)
    if existing:
        return existing, False
    doc_id = "DOC-" + digest[:10]
    dest = src
    if preserve_original:
        paths.uploads.mkdir(parents=True, exist_ok=True)
        dest = paths.uploads / f"{doc_id}{ext}"
        if src.resolve() != dest.resolve():
            shutil.copy2(src, dest)
    row = {"document_id": doc_id, "document_title": src.stem, "source_name": "Unknown source", "source_type": EXT_TYPE[ext],
           "document_category": "uncategorized", "file_path": str(dest), "document_hash": digest,
           "extraction_status": "pending", "processing_status": "pending"}
    row.update({k: v for k, v in (overrides or {}).items() if v not in (None, "")})
    repo.add(row)
    return repo.get(doc_id), True
