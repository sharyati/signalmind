"""Text cleaning + deterministic sentence segmentation (regex based, abbreviation aware)."""
from __future__ import annotations

import re
import unicodedata

_BOILERPLATE = [
    re.compile(r"^\s*page\s+\d+(\s+of\s+\d+)?\s*$", re.I),
    re.compile(r"^\s*\d+\s*$"),
    re.compile(r"all rights reserved", re.I),
    re.compile(r"^\s*(subscribe|sign up) (to|for) our newsletter", re.I),
    re.compile(r"^\s*(click here|read more|share this|follow us)\b", re.I),
    re.compile(r"we use cookies", re.I),
    re.compile(r"^\s*(advertisement|sponsored content)\s*$", re.I),
]
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ABBREV = ["Inc.", "Corp.", "Ltd.", "Co.", "Cos.", "Dr.", "Mr.", "Mrs.", "Ms.", "No.", "vs.", "St.", "Jr.", "Sr.", "U.S.",
           "U.K.", "e.g.", "i.e.", "approx.", "est.", "Jan.", "Feb.", "Mar.", "Apr.", "Jun.", "Jul.", "Aug.", "Sep.",
           "Sept.", "Oct.", "Nov.", "Dec.", "Fig.", "Vol.", "Mt.", "Pty.", "Gov.", "Sen."]
_DOT = "\u2024"  # one-dot leader used as a protective placeholder


def clean_text(text: str) -> str:
    """Normalise Unicode and whitespace, repair PDF hyphenation, drop boilerplate lines.
    Keeps numbers, dates and capitalisation (entity names) untouched; keeps '#' headings on their own line."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00ad", "")
    text = _CTRL.sub(" ", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # de-hyphenate "manu-\nfacturing"
    paragraphs: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        buf: list[str] = []
        for line in block.split("\n"):
            line = line.strip()
            if not line or any(rx.search(line) for rx in _BOILERPLATE if len(line) < 120):
                continue
            if line.startswith("#"):
                if buf:
                    paragraphs.append(" ".join(buf)); buf = []
                paragraphs.append(re.sub(r"[ \t]+", " ", line))
            else:
                buf.append(line)
        if buf:
            paragraphs.append(re.sub(r"[ \t]+", " ", " ".join(buf)))
    return "\n\n".join(p for p in paragraphs if p.strip())


def split_sentences(text: str) -> list[str]:
    """Split on sentence-final punctuation followed by a capital/digit; protects common abbreviations."""
    if not text.strip():
        return []
    protected = text
    for ab in _ABBREV:
        protected = protected.replace(ab, ab.replace(".", _DOT))
    protected = re.sub(r"(?<=\d)\.(?=\d)", _DOT, protected)  # decimals: 3.5
    parts = re.split(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9\"“(])", protected)
    return [p.replace(_DOT, ".").strip() for p in parts if p.strip()]


def sentence_spans(text: str) -> list[tuple[str, int, int]]:
    """(sentence, start, end) offsets of each sentence inside `text`."""
    out, cursor = [], 0
    for s in split_sentences(text):
        i = text.find(s, cursor)
        if i < 0:
            i = cursor
        out.append((s, i, i + len(s)))
        cursor = i + len(s)
    return out


def normalize_for_match(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s%$.-]", " ", s.lower())).strip()
