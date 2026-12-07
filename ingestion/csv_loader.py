"""CSV loading: each row becomes one paragraph ('col: value; ...'); text-like columns are used verbatim."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from nlp.date_utils import parse_date_string

TEXT_COLS = ("text", "content", "body", "summary", "description", "article", "abstract")
DATE_COLS = ("date", "publication_date", "published", "published_at", "timestamp")


def load_csv(path: Path) -> dict:
    try:
        df = pd.read_csv(path)
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")
    df = df.dropna(how="all")
    cols = {c.lower(): c for c in df.columns}
    text_col = next((cols[c] for c in TEXT_COLS if c in cols), None)
    title_col = cols.get("title") or cols.get("headline")
    paras = []
    for i, row in df.iterrows():
        if text_col:
            head = f"{row[title_col]}. " if title_col and pd.notna(row[title_col]) else ""
            paras.append(head + str(row[text_col]))
        else:
            paras.append(f"Row {i + 1}: " + "; ".join(f"{c}: {v}" for c, v in row.items() if pd.notna(v)) + ".")
    meta: dict = {"document_title": Path(path).stem.replace("_", " ")}
    dcol = next((cols[c] for c in DATE_COLS if c in cols), None)
    if dcol is not None:
        dates = [d for d in (parse_date_string(str(v)) for v in df[dcol].dropna()) if d]
        if dates:
            meta["publication_date"] = max(dates)  # latest row date; limitation documented in docs/methodology.md
    return {"pages": ["\n\n".join(paras)], "meta": meta}
