import shutil
from dataclasses import asdict

import streamlit as st

from llm.model_manager import recommend, system_ram_gb
from ui import setup, _run
from visualization.theme import show_df

svc = setup("Settings")
st.header("Settings and About")
s = svc.settings
tab1, tab2, tab3, tab4 = st.tabs(["Local LLM", "Pipeline & thresholds", "Data & backup", "About & ethics"])
with tab1:
    stt = svc.models.status()
    st.write(f"**Status:** {stt['message']}")
    ram = system_ram_gb()
    rec = recommend(ram)
    st.caption(f"Detected RAM: {ram} GB → {rec['tier']}. Suggestions (verify sizes/licences on ollama.com/library; SignalMind never downloads a model for you): " + ", ".join(f"`ollama pull {m}` ({z})" for m, z in rec["models"]))
    s.llm_enabled = st.toggle("Use local LLM when available", value=s.llm_enabled)
    names = [m["name"] for m in stt["models"]]
    s.llm_model = st.selectbox("Installed model", [""] + names, index=([""] + names).index(s.llm_model) if s.llm_model in names else 0) if names else ""
    c1, c2, c3 = st.columns(3)
    s.temperature = c1.slider("Temperature", 0.0, 1.0, float(s.temperature), 0.05)
    s.num_ctx = c2.select_slider("Context length", [2048, 4096, 8192], value=s.num_ctx if s.num_ctx in (2048, 4096, 8192) else 4096)
    s.max_output_tokens = c3.slider("Max output tokens", 128, 1500, int(s.max_output_tokens), 32)
    s.llm_host = st.text_input("Ollama host", s.llm_host)
with tab2:
    c1, c2, c3 = st.columns(3)
    s.chunk_size_tokens = c1.number_input("Chunk size (≈ tokens)", 100, 1000, int(s.chunk_size_tokens), 25)
    s.chunk_overlap_tokens = c2.number_input("Chunk overlap", 0, 250, int(s.chunk_overlap_tokens), 5)
    s.top_k = c3.number_input("Top-K", 3, 20, int(s.top_k))
    s.graph_depth = c1.slider("Graph traversal depth", 1, 4, int(s.graph_depth))
    s.zscore_threshold = c2.slider("Z-score threshold", 1.0, 4.0, float(s.zscore_threshold), 0.1)
    s.isolation_contamination = c3.slider("Isolation Forest contamination", 0.01, 0.3, float(s.isolation_contamination), 0.01)
    s.rolling_window = c1.slider("Recent window (periods)", 2, 8, int(s.rolling_window))
    s.min_periods = c2.slider("Minimum periods of history", 4, 20, int(s.min_periods))
    s.min_independent_sources = c3.slider("Min independent sources for an emerging signal", 1, 5, int(s.min_independent_sources))
    s.dedup_similarity = c1.slider("Near-duplicate similarity", 0.6, 0.99, float(s.dedup_similarity), 0.01)
    s.embedding_backend = c2.selectbox("Embedding backend (restart + reprocess to apply)", ["auto", "sentence-transformers", "lsa"], index=["auto", "sentence-transformers", "lsa"].index(s.embedding_backend))
    s.embedding_model = c3.text_input("Embedding model", s.embedding_model)
    st.caption("Changing chunk size/overlap or the embedding backend requires reprocessing: use the button below, then restart the app for a backend change.")
    if st.button("Reprocess everything with these settings"):
        s.save(svc.paths); _run(svc, None) if False else None
        from services import run_full_pipeline
        run_full_pipeline(svc, None, force=True); st.success("Done."); st.rerun()
if st.button("Save settings", type="primary"):
    s.save(svc.paths)
    st.success("Saved to " + str(svc.paths.settings_file))
with tab3:
    st.write({"data directory": str(svc.paths.root), "database": str(svc.paths.db), "graph": str(svc.paths.graph_file), "vector store": svc.store.kind})
    if st.button("Create backup (zip of the data directory)"):
        out = shutil.make_archive(str(svc.paths.exports.parent / "signalmind_backup"), "zip", svc.paths.root)
        st.success(f"Backup written: {out}")
with tab4:
    st.markdown("""
**Method.** Documents → cleaning → sentence-aware chunks → gazetteer/pattern (+ optional spaCy) entities → rule-based events and relations with provenance →
embeddings + BM25 + knowledge graph → de-duplicated time series → z-score / Isolation Forest signals → evidence-scored hypotheses → verification.

**What this is not.** Not a forecasting system. Observed trend, statistical anomaly, emerging signal, hypothesis and verified outcome are different things; only the first four are produced here.

**Ethics.** Demonstration documents are synthetic and say so; fictional companies are used for invented events. Use only documents you are entitled to use; the app never scrapes the web or bypasses paywalls.
Rule-based extraction can be wrong - always open the cited passage. See `docs/ethical_considerations.md`.
""")
