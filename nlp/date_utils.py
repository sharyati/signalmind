"""Date extraction with explicit precision. Never invents a date: no match -> nothing returned."""
from __future__ import annotations

import re
from datetime import date, timedelta

_MONTHS = {"january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7, "august": 8,
           "september": 9, "october": 10, "november": 11, "december": 12,
           "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9,
           "oct": 10, "nov": 11, "dec": 12}
_MON = r"(?P<mon>January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec)\.?"

_PATTERNS = [
    ("iso", re.compile(r"\b(?P<y>(?:19|20)\d{2})-(?P<m>\d{2})-(?P<d>\d{2})\b"), "day"),
    ("dmy", re.compile(r"\b(?P<d>\d{1,2})(?:st|nd|rd|th)?\s+" + _MON + r",?\s+(?P<y>(?:19|20)\d{2})\b"), "day"),
    ("mdy", re.compile(r"\b" + _MON + r"\s+(?P<d>\d{1,2})(?:st|nd|rd|th)?,?\s+(?P<y>(?:19|20)\d{2})\b"), "day"),
    ("my", re.compile(r"\b" + _MON + r",?\s+(?P<y>(?:19|20)\d{2})\b"), "month"),
    ("q", re.compile(r"\bQ(?P<q>[1-4])\s+(?P<y>(?:19|20)\d{2})\b"), "quarter"),
    ("dm", re.compile(r"\b(?P<d>\d{1,2})(?:st|nd|rd|th)?\s+" + _MON + r"\b"), "day"),
    ("md", re.compile(r"\b" + _MON + r"\s+(?P<d>\d{1,2})(?:st|nd|rd|th)?\b(?!\s*,?\s*\d{4})"), "day"),
]


def to_date(s: str | None) -> date | None:
    if not s:
        return None
    try:
        return date.fromisoformat(str(s)[:10])
    except ValueError:
        return None


def find_dates(text: str, ref_date: date | str | None = None) -> list[dict]:
    """Return [{start, end, iso, precision, surface}]. Year-less dates ("12 February") need `ref_date`
    (usually the publication date); without one they are skipped rather than guessed."""
    ref = to_date(ref_date) if isinstance(ref_date, str) else ref_date
    taken: list[tuple[int, int]] = []
    out: list[dict] = []
    for name, rx, precision in _PATTERNS:
        for m in rx.finditer(text):
            s, e = m.span()
            if any(s < te and e > ts for ts, te in taken):
                continue
            g = m.groupdict()
            try:
                if name == "iso":
                    d = date(int(g["y"]), int(g["m"]), int(g["d"]))
                elif name == "q":
                    d = date(int(g["y"]), 3 * (int(g["q"]) - 1) + 1, 1)
                elif name in ("my",):
                    d = date(int(g["y"]), _MONTHS[g["mon"].lower().rstrip(".")], 1)
                elif name in ("dmy", "mdy"):
                    d = date(int(g["y"]), _MONTHS[g["mon"].lower().rstrip(".")], int(g["d"]))
                else:  # year-less
                    if ref is None:
                        continue
                    mon = _MONTHS[g["mon"].lower().rstrip(".")]
                    d = date(ref.year, mon, int(g["d"]))
                    if d > ref + timedelta(days=30):
                        d = date(ref.year - 1, mon, int(g["d"]))
            except (ValueError, KeyError):
                continue
            taken.append((s, e))
            out.append({"start": s, "end": e, "iso": d.isoformat(), "precision": precision, "surface": m.group(0)})
    return sorted(out, key=lambda x: x["start"])


def parse_date_string(s: str | None) -> str | None:
    """Normalise a metadata date string (ISO, 'March 5, 2026', '2026/03/05', ...) to YYYY-MM-DD or None."""
    if not s:
        return None
    s = str(s).strip()
    m = re.match(r"^((?:19|20)\d{2})[-/.](\d{1,2})[-/.](\d{1,2})", s)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3))).isoformat()
        except ValueError:
            return None
    found = find_dates(s)
    return found[0]["iso"] if found else None
