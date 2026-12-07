"""HTML loading with BeautifulSoup (local files only - SignalMind never scrapes the web)."""
from __future__ import annotations

from pathlib import Path

from bs4 import BeautifulSoup

from nlp.date_utils import parse_date_string


def _meta(soup: BeautifulSoup, *names: str) -> str | None:
    for n in names:
        tag = soup.find("meta", attrs={"property": n}) or soup.find("meta", attrs={"name": n})
        if tag and tag.get("content"):
            return tag["content"].strip()
    return None


def load_html(path: Path) -> dict:
    raw = Path(path).read_bytes().decode("utf-8", errors="replace")
    soup = BeautifulSoup(raw, "lxml")
    meta: dict = {}
    title = _meta(soup, "og:title") or (soup.title.string.strip() if soup.title and soup.title.string else None)
    meta["document_title"] = title or Path(path).stem.replace("_", " ")
    meta["author"] = _meta(soup, "author", "article:author")
    meta["source_name"] = _meta(soup, "og:site_name", "publisher")
    canonical = soup.find("link", rel="canonical")
    meta["source_url"] = (canonical.get("href") if canonical else None) or _meta(soup, "og:url")
    date = _meta(soup, "article:published_time", "date", "DC.date", "pubdate")
    if not date:
        t = soup.find("time", attrs={"datetime": True})
        date = t["datetime"] if t else None
    meta["publication_date"] = parse_date_string(date)
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "form", "aside"]):
        tag.decompose()
    for h in soup.find_all(["h1", "h2", "h3"]):
        h.string = "# " + h.get_text(" ", strip=True)
    body = soup.body or soup
    text = body.get_text("\n")
    return {"pages": [text], "meta": {k: v for k, v in meta.items() if v}}
