import json
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from ingestion.document_deduplication import near_duplicate_groups
from ingestion.ingestion_pipeline import IngestionPipeline
from ui import pipeline_controls, setup, show_document, _run
from visualization.theme import show_df

svc = setup("Document Intelligence")
st.header("Document Intelligence")
ing = IngestionPipeline(svc.db, svc.paths)

with st.expander("Upload documents", expanded=svc.db.scalar("SELECT COUNT(*) FROM documents") == 0):
    files = st.file_uploader("PDF, TXT, CSV, Markdown or HTML (multiple allowed)", type=["pdf", "txt", "csv", "md", "markdown", "html", "htm"], accept_multiple_files=True)
    c1, c2, c3 = st.columns(3)
    src = c1.text_input("Source name (optional)")
    cat = c2.text_input("Category (optional)", value="")
    pub = c3.date_input("Publication date (optional)", value=None)
    if files and st.button("Ingest uploaded files", type="primary"):
        tmp = svc.paths.uploads / "_incoming"
        tmp.mkdir(parents=True, exist_ok=True)
        results = []
        for f in files:
            p = tmp / f.name
            p.write_bytes(f.getbuffer())
            results.append(ing.ingest_file(p, {"source_name": src or None, "document_category": cat or None, "publication_date": pub.isoformat() if pub else None}))
            p.unlink(missing_ok=True)
        show_df(st, pd.DataFrame(results))
        st.info("Click “Process pending documents” below to extract entities, events and update the graph.")
    st.markdown("**Or paste research text**")
    t = st.text_input("Title", key="pt")
    body = st.text_area("Text", height=120, key="pb")
    if body.strip() and st.button("Ingest pasted text"):
        st.write(ing.ingest_pasted_text(body, t or "Pasted text", {"publication_date": pub.isoformat() if pub else None}))
pipeline_controls(svc, "docs")

docs = svc.docs.list()
if not docs:
    st.stop()
st.subheader("Document library")
f1, f2, f3, f4 = st.columns(4)
q = f1.text_input("Search title/text")
cats = f2.multiselect("Category", svc.docs.categories())
d_from = f3.date_input("From", value=None, key="df")
d_to = f4.date_input("To", value=None, key="dt")
rows = svc.docs.list(text=q or None, date_from=d_from.isoformat() if d_from else None, date_to=d_to.isoformat() if d_to else None)
if cats:
    rows = [r for r in rows if r["document_category"] in cats]
df = pd.DataFrame(rows)[["document_id", "document_title", "source_name", "publication_date", "document_category", "source_type", "extraction_status", "processing_status", "is_synthetic"]]
show_df(st, df)
st.caption(f"{len(rows)} of {len(docs)} documents. Documents without a publication date are excluded from time-based analysis.")

sel = st.selectbox("Preview a document", [r["document_id"] for r in rows], format_func=lambda i: f"{i} · {next(r['document_title'] for r in rows if r['document_id'] == i)}") if rows else None
if sel:
    a, b = st.columns([3, 2])
    with a:
        show_document(svc, sel)
    with b:
        st.markdown("##### Entities in this document")
        ents = svc.db.query("SELECT e.canonical_name name, e.entity_type type, COUNT(*) mentions, MIN(m.method) method FROM mentions m JOIN entities e USING(entity_id) WHERE m.document_id=? GROUP BY e.entity_id ORDER BY mentions DESC", (sel,))
        show_df(st, pd.DataFrame(ents))
        st.markdown("##### Events in this document")
        ev = svc.db.query("SELECT event_type, event_date, polarity, extraction_confidence conf, supporting_text FROM events WHERE document_id=?", (sel,))
        show_df(st, pd.DataFrame(ev))

st.subheader("Manage")
m1, m2 = st.columns(2)
chosen = m1.multiselect("Select documents", [r["document_id"] for r in rows])
if m1.button("Reprocess selected") and chosen:
    ing.mark_for_reprocessing(chosen)
    _run(svc, None)
if m2.button("Delete selected", type="secondary") and chosen:
    for d in chosen:
        ing.delete_document(d)
    st.success(f"Deleted {len(chosen)} document(s). Re-run “Process pending documents” to refresh vectors, graph and signals.")
    st.rerun()
errs = svc.docs.errors()
if errs:
    st.subheader("Processing errors")
    show_df(st, pd.DataFrame(errs))
st.subheader("Near-duplicate groups")
texts = {r["document_id"]: r["t"] for r in svc.db.query("SELECT document_id, GROUP_CONCAT(text,' ') t FROM chunks GROUP BY document_id")}
groups = near_duplicate_groups(texts, svc.settings.dedup_similarity)
st.write(f"{len(groups)} group(s) at similarity ≥ {svc.settings.dedup_similarity} (exact file duplicates are rejected at upload by SHA-256).")
for g in groups:
    st.caption(" · ".join(g))
