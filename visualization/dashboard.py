"""Chart builders for the overview page. Every number is read from the SQLite database (nothing hard-coded)."""
from __future__ import annotations

import pandas as pd
import plotly.express as px

from visualization.theme import plotly_layout


def counts(db) -> dict:
    return {"documents": db.scalar("SELECT COUNT(*) FROM documents"), "processed": db.scalar("SELECT COUNT(*) FROM documents WHERE processing_status='processed'"),
            "entities": db.scalar("SELECT COUNT(*) FROM entities"), "events": db.scalar("SELECT COUNT(*) FROM events"),
            "relations": db.scalar("SELECT COUNT(*) FROM relations"), "hypotheses": db.scalar("SELECT COUNT(*) FROM hypotheses WHERE status != 'rejected'"),
            "signals": db.scalar("SELECT COUNT(*) FROM signals")}


def ingestion_over_time(db):
    df = pd.DataFrame(db.query("SELECT publication_date d FROM documents WHERE publication_date IS NOT NULL"))
    if df.empty:
        return plotly_layout(px.bar(), 280)
    df["m"] = pd.to_datetime(df.d).dt.to_period("W").astype(str).str.split("/").str[0]
    return plotly_layout(px.bar(df.groupby("m").size().reset_index(name="documents"), x="m", y="documents"), 300, "Documents by publication week")


def entity_frequency(db, top: int = 12):
    df = pd.DataFrame(db.query("SELECT e.canonical_name n, e.entity_type t, COUNT(DISTINCT m.document_id) docs FROM mentions m JOIN entities e USING(entity_id) "
                               "GROUP BY e.entity_id ORDER BY docs DESC LIMIT ?", (top,)))
    return plotly_layout(px.bar(df.iloc[::-1], x="docs", y="n", color="t", orientation="h") if len(df) else px.bar(), 360, "Entities by document frequency")


def event_frequency(db):
    df = pd.DataFrame(db.query("SELECT event_type, polarity, COUNT(*) n FROM events GROUP BY 1,2"))
    return plotly_layout(px.bar(df, x="event_type", y="n", color="polarity") if len(df) else px.bar(), 320, "Extracted events by type")


def topic_trends(db):
    df = pd.DataFrame(db.query("SELECT t.label, d.publication_date d FROM doc_topics dt JOIN topics t USING(topic_id) JOIN documents d USING(document_id) WHERE d.publication_date IS NOT NULL"))
    if df.empty:
        return plotly_layout(px.line(), 320)
    df["m"] = pd.to_datetime(df.d).dt.to_period("M").astype(str)
    return plotly_layout(px.line(df.groupby(["m", "label"]).size().reset_index(name="docs"), x="m", y="docs", color="label", markers=True), 340, "Topic clusters by month")


def most_connected(G, top: int = 12):
    from knowledge_graph.graph_metrics import compute_metrics
    t = compute_metrics(G)["table"]
    if t.empty:
        return plotly_layout(px.bar(), 340), t
    d = t.head(top).iloc[::-1]
    return plotly_layout(px.bar(d, x="pagerank", y="label", color="type", orientation="h"), 360, "Most central entities (PageRank)"), t
