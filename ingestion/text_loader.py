"""TXT / Markdown loading with optional `---` front-matter metadata."""
from __future__ import annotations

import re
from pathlib import Path

from nlp.date_utils import parse_date_string

KEY_ALIASES = {"date": "publication_date", "published": "publication_date", "publication_date": "publication_date",
               "source": "source_name", "source_name": "source_name", "publisher": "source_name", "type": "source_type",
               "source_type": "source_type", "category": "document_category", "document_category": "document_category",
               "author": "author", "url": "source_url", "source_url": "source_url", "title": "document_title",
               "synthetic": "is_synthetic", "document_title": "document_title"}


def parse_front_matter(text: str) -> tuple[dict, str]:
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?", text, re.S)
    if not m:
        return {}, text
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            key = KEY_ALIASES.get(k.strip().lower())
            if key:
                meta[key] = v.strip().strip("\"'")
    if "is_synthetic" in meta:
        meta["is_synthetic"] = 1 if str(meta["is_synthetic"]).lower() in ("true", "1", "yes") else 0
    if "publication_date" in meta:
        meta["publication_date"] = parse_date_string(meta["publication_date"])
    return meta, text[m.end():]


def read_text_file(path: Path) -> str:
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def load_text(path: Path) -> dict:
    text = read_text_file(path)
    meta, body = parse_front_matter(text)
    title = meta.get("document_title")
    if not title:
        m = re.search(r"^#\s+(.+)$", body, re.M)
        if m:
            title = m.group(1).strip()
        else:
            first = next((ln.strip() for ln in body.splitlines() if ln.strip()), "")
            title = first if 0 < len(first) < 120 and not first.endswith(".") else Path(path).stem.replace("_", " ")
    meta["document_title"] = title
    return {"pages": [body], "meta": meta}
