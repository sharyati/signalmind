"""Sentence-aware chunking with overlap. 'Tokens' are approximated by whitespace words (configurable sizes)."""
from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass

from nlp.text_cleaning import clean_text, split_sentences


@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    chunk_index: int
    page: int | None
    section: str | None
    text: str
    n_tokens: int
    text_hash: str

    def to_dict(self) -> dict:
        return asdict(self)


def count_tokens(text: str) -> int:
    return len(text.split())


def _is_heading(par: str) -> str | None:
    if par.startswith("#"):
        return par.lstrip("# ").strip() or None
    if 2 < len(par) < 80 and par.upper() == par and re.search(r"[A-Z]{3}", par) and not par.endswith("."):
        return par.strip()
    return None


def _split_long(sentence: str, max_tokens: int) -> list[str]:
    words = sentence.split()
    return [" ".join(words[i:i + max_tokens]) for i in range(0, len(words), max_tokens)]


def chunk_document(document_id: str, pages: list[str], chunk_size: int = 500, overlap: int = 75) -> list[Chunk]:
    """Chunks never span pages (so page numbers stay exact) and never split a sentence unless the
    sentence alone exceeds `chunk_size`. Overlap is made of whole trailing sentences."""
    chunk_size = max(20, int(chunk_size))
    overlap = max(0, min(int(overlap), chunk_size // 2))
    chunks: list[Chunk] = []

    def emit(sents: list[str], page: int | None, section: str | None):
        text = " ".join(sents).strip()
        if not text:
            return
        idx = len(chunks)
        chunks.append(Chunk(f"{document_id}-C{idx:03d}", document_id, idx, page, section, text, count_tokens(text),
                            hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]))

    for page_no, raw in enumerate(pages, start=1):
        cleaned = clean_text(raw)
        if not cleaned:
            continue
        section: str | None = None
        units: list[tuple[str, str | None]] = []  # (sentence, section)
        for par in cleaned.split("\n\n"):
            h = _is_heading(par)
            if h:
                section = h
                continue
            for s in split_sentences(par):
                for piece in (_split_long(s, chunk_size) if count_tokens(s) > chunk_size else [s]):
                    units.append((piece, section))
        cur: list[str] = []
        cur_tokens = 0
        cur_section = units[0][1] if units else None
        for sent, sec in units:
            t = count_tokens(sent)
            if cur and cur_tokens + t > chunk_size:
                emit(cur, page_no, cur_section)
                carry: list[str] = []
                carried = 0
                for prev in reversed(cur):
                    pt = count_tokens(prev)
                    if carried + pt > overlap:
                        break
                    carry.insert(0, prev); carried += pt
                cur, cur_tokens, cur_section = carry, carried, sec
            if not cur:
                cur_section = sec
            cur.append(sent)
            cur_tokens += t
        if cur and (not chunks or " ".join(cur) != chunks[-1].text):
            # avoid emitting a chunk that is purely the overlap tail of the previous one
            if not (len(cur) and chunks and chunks[-1].page == page_no and all(s in chunks[-1].text for s in cur)
                    and sum(count_tokens(s) for s in cur) <= overlap):
                emit(cur, page_no, cur_section)
    return chunks
