"""Builds de-duplicated, source-aware time series for trend detection.

Date bases (never mixed silently):
  publication : when a document was published - available for every dated document; measures *reporting* intensity.
  event       : date written inside the event sentence - only for events that state one; measures *when things happened*.
De-duplication: near-duplicate documents (syndicated copies, TF-IDF cosine >= threshold) collapse to one representative,
so four copies of one wire story count once. Source concentration is exposed via distinct-source counts."""
from __future__ import annotations

import pandas as pd

from database.sqlite_manager import Database, loads
from ingestion.document_deduplication import near_duplicate_groups, representative_map


def doc_table(db: Database, threshold: float = 0.85) -> pd.DataFrame:
    docs = pd.DataFrame(db.query("SELECT document_id, document_title, source_name, source_type, publication_date FROM documents "
                                 "WHERE processing_status='processed'"))
    if docs.empty:
        return pd.DataFrame(columns=["document_id", "source_name", "publication_date", "representative", "is_duplicate"])
    texts = {r["document_id"]: r["t"] for r in db.query("SELECT document_id, GROUP_CONCAT(text, ' ') t FROM chunks GROUP BY document_id")}
    groups = near_duplicate_groups(texts, threshold)
    rep = representative_map(groups, dict(zip(docs.document_id, docs.publication_date)))
    docs["representative"] = docs.document_id.map(lambda d: rep.get(d, d))
    docs["is_duplicate"] = docs.document_id != docs.representative
    docs["pub"] = pd.to_datetime(docs.publication_date, errors="coerce")
    return docs


def choose_freq(dates: pd.Series) -> str:
    d = dates.dropna()
    if d.empty:
        return "W"
    return "W" if (d.max() - d.min()).days <= 240 else "M"


def _period(s: pd.Series, freq: str) -> pd.Series:
    return s.dt.to_period("W-SUN" if freq == "W" else "M")


def event_frame(db: Database) -> pd.DataFrame:
    rows = db.query("SELECT e.event_id, e.event_type, e.document_id, e.chunk_id, e.event_date, e.publication_date, e.polarity, "
                    "e.extraction_confidence, e.involved_entities, e.supporting_text FROM events e")
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["entities"] = df.involved_entities.map(lambda s: loads(s, []))
    df["pub"] = pd.to_datetime(df.publication_date, errors="coerce")
    df["evt"] = pd.to_datetime(df.event_date, errors="coerce")
    return df


def build_series(items: pd.DataFrame, key_col: str, date_col: str, docs: pd.DataFrame, freq: str,
                 periods: pd.PeriodIndex | None = None):
    """items must have `document_id`, `key_col` (scalar), `date_col` (datetime). Returns (counts, sources, periods, detail):
    counts[period, key] = number of DISTINCT representative documents; sources[period, key] = distinct source names;
    detail = the underlying (period, key, document, source) rows."""
    if items.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.PeriodIndex([], freq="W-SUN"), pd.DataFrame()
    d = items.dropna(subset=[date_col]).merge(docs[["document_id", "representative", "source_name"]], on="document_id", how="left")
    d = d[~d.document_id.isin(docs.loc[docs.is_duplicate, "document_id"])]  # keep only representatives
    d["period"] = _period(d[date_col], freq)
    lo, hi = d.period.min(), d.period.max()
    idx = periods if periods is not None else pd.period_range(lo, hi, freq=lo.freq)
    counts = d.groupby(["period", key_col]).document_id.nunique().unstack(fill_value=0).reindex(idx, fill_value=0)
    sources = d.groupby(["period", key_col]).source_name.nunique().unstack(fill_value=0).reindex(idx, fill_value=0)
    return counts, sources, idx, d


def entity_items(db: Database) -> pd.DataFrame:
    rows = db.query("SELECT DISTINCT m.document_id, m.entity_id, d.publication_date FROM mentions m JOIN documents d USING(document_id) "
                    "JOIN entities e USING(entity_id) WHERE e.entity_type NOT IN ('Location')")
    df = pd.DataFrame(rows)
    if not df.empty:
        df["pub"] = pd.to_datetime(df.publication_date, errors="coerce")
    return df


def topic_items(db: Database) -> pd.DataFrame:
    df = pd.DataFrame(db.query("SELECT dt.document_id, dt.topic_id, t.label, d.publication_date FROM doc_topics dt JOIN topics t USING(topic_id) "
                               "JOIN documents d USING(document_id)"))
    if not df.empty:
        df["pub"] = pd.to_datetime(df.publication_date, errors="coerce")
        df["topic_key"] = df.topic_id + " · " + df.label
    return df
