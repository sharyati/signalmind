"""Shared Streamlit scaffolding: page setup, cached services, pipeline controls, document viewer."""
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from config import APP_NAME, APP_SUBTITLE
from services import build_services, run_full_pipeline
from visualization.theme import AMBER, CSS, CYAN, RED, badge, pill


@st.cache_resource(show_spinner="Opening SignalMind…")
def get_services():
    return build_services()


def setup(title: str, icon: str = "🛰️"):
    st.set_page_config(page_title=f"{APP_NAME} · {title}", page_icon=icon, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    svc = get_services()
    info = svc.backends_info()
    neural = not info["embedding_backend"].startswith("lsa")
    llm_ready = svc.models.status()["ready"]
    pills = (pill("Runs locally · no cloud", "ok")
             + pill("Neural embeddings" if neural else "Fallback embeddings (LSA)", "ok" if neural else "warn")
             + pill("ChromaDB" if info["vector_store"] == "chromadb" else "NumPy vector store", "ok" if info["vector_store"] == "chromadb" else "warn")
             + pill("Local LLM ready" if llm_ready else "No LLM - extractive answers", "ok" if llm_ready else "off"))
    st.markdown(f'<div class="sm-hero"><div><div class="t">SIGNAL<b>MIND</b></div><div class="s">{APP_SUBTITLE}</div><div class="sm-pills">{pills}</div></div></div>',
                unsafe_allow_html=True)
    with st.sidebar:
        n_docs, n_chunks = svc.db.scalar("SELECT COUNT(*) FROM documents"), svc.db.scalar("SELECT COUNT(*) FROM chunks")
        rows = [("ok" if neural else "warn", "Embeddings", info["embedding_backend"]),
                ("ok" if info["vector_store"] == "chromadb" else "warn", "Vector store", info["vector_store"]),
                ("ok" if info["spacy_ner"] else "warn", "Entity recognition", "gazetteer + spaCy" if info["spacy_ner"] else "gazetteer + rules"),
                ("ok" if llm_ready else "off", "Language model", svc.settings.llm_model if llm_ready else "not in use")]
        st.markdown('<div class="sm-side-h">System</div>' + "".join(f'<div class="sm-side-row"><span class="sm-dot {lv}"></span><span>{k}: <b>{v}</b></span></div>' for lv, k, v in rows)
                    + f'<div class="sm-side-row"><span class="sm-dot off"></span><span>Corpus: <b>{n_docs} documents, {n_chunks} chunks</b></span></div>', unsafe_allow_html=True)
    return svc


def need_data(svc, what: str = "analysis") -> bool:
    """Show an empty-state with the one-click demo loader; returns True when there is data."""
    if svc.db.scalar("SELECT COUNT(*) FROM documents WHERE processing_status='processed'") > 0:
        return True
    st.info(f"No processed documents yet, so there is nothing to show for {what}.")
    pipeline_controls(svc, key="empty")
    return False


def pipeline_controls(svc, key: str = "home"):
    c1, c2 = st.columns(2)
    if c1.button("Load synthetic demo corpus and run the full pipeline", key=f"demo_{key}", type="primary"):
        from scripts.generate_sample_data import generate
        generate(svc.paths.sample_corpus)
        _run(svc, svc.paths.sample_corpus)
    if c2.button("Process pending documents (uploads)", key=f"proc_{key}"):
        _run(svc, None)


def _run(svc, input_dir):
    bar = st.progress(0.0, text="Starting…")
    with st.spinner("Running pipeline - the first run downloads nothing unless a neural embedding model is configured."):
        out = run_full_pipeline(svc, input_dir, progress=lambda f, m: bar.progress(min(1.0, f), text=m))
    bar.empty()
    st.success(f"Pipeline finished in {out['seconds']} s: {out['steps'].get('graph', {}).get('nodes', 0)} graph nodes, "
               f"{out['steps'].get('signals', {}).get('emerging', 0)} emerging signals, {out['steps'].get('hypotheses', {}).get('count', 0)} hypotheses.")
    st.rerun()


def load_document(svc, document_id: str) -> tuple[dict | None, list[dict]]:
    row = svc.docs.get(document_id)
    chunks = svc.db.query("SELECT chunk_id, page, section, text FROM chunks WHERE document_id=? ORDER BY chunk_index", (document_id,))
    return row, chunks


def show_document(svc, document_id: str, highlight: str | None = None, key: str = "doc"):
    row, chunks = load_document(svc, document_id)
    if not row:
        st.warning(f"Document {document_id} not found.")
        return
    badges = (badge("SYNTHETIC DEMO", AMBER) if row.get("is_synthetic") else "") + badge(row["document_category"] or "uncategorised", CYAN)
    st.markdown(f"#### {row['document_title']}  \n{badges}", unsafe_allow_html=True)
    st.caption(f"{document_id} · {row['source_name']} · {row['publication_date'] or 'date unknown'} · {row['source_type']} · {row.get('source_url') or 'no URL'}")
    for c in chunks:
        txt = c["text"]
        if highlight and highlight in txt:
            txt = txt.replace(highlight, f"**{highlight}**")
        st.markdown(f"<div class='sm-ev'><small>{c['chunk_id']} · page {c['page']}</small><br>{txt}</div>", unsafe_allow_html=True)


def link(label: str, page: str):
    try:
        st.page_link(page, label=label)
    except Exception:
        st.caption(label)
