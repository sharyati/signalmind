import pandas as pd
import streamlit as st

from database.sqlite_manager import dumps
from retrieval.retrieval_pipeline import MODE_LABELS, MODES
from ui import need_data, setup, show_document
from visualization.theme import AMBER, CYAN, RED, badge, show_df

svc = setup("Research Assistant")
st.header("Research Assistant")
if not need_data(svc, "research questions"):
    st.stop()
EXAMPLES = ["What are the emerging risks involving semiconductor manufacturing?", "Which companies are repeatedly associated with component shortages?",
            "Which events are connected to shipping disruptions?", "Which industries might be affected if microcontroller shortages continue?",
            "Is there evidence that the microcontroller shortage is easing?"]
ex = st.selectbox("Example questions", ["(type your own)"] + EXAMPLES)
question = st.text_input("Ask a question about the corpus", value="" if ex.startswith("(") else ex)
c1, c2, c3 = st.columns([2, 1, 1])
mode = c1.radio("Retrieval mode", MODES, format_func=lambda m: MODE_LABELS[m], horizontal=True, index=2)
compare = c2.checkbox("Compare all three modes")
use_llm = c3.checkbox("Use local LLM if ready", value=True)
with st.expander("Filters"):
    f1, f2, f3 = st.columns(3)
    cat = f1.selectbox("Category", ["(any)"] + svc.docs.categories())
    d1 = f2.date_input("Published from", value=None)
    d2 = f3.date_input("Published to", value=None)
filters = {k: v for k, v in {"category": None if cat.startswith("(") else cat, "date_from": d1.isoformat() if d1 else None, "date_to": d2.isoformat() if d2 else None}.items() if v}
k = st.slider("Top-K passages", 3, 15, svc.settings.top_k)
svc.settings.top_k = k


def render(ans, res, tag):
    method = ans.generation_method
    col = CYAN if method.startswith("ollama") else AMBER
    st.markdown(badge(MODE_LABELS[res.mode], CYAN) + badge(method, col) + badge("sufficient evidence" if ans.sufficient_evidence else "insufficient evidence", CYAN if ans.sufficient_evidence else RED), unsafe_allow_html=True)
    st.markdown(f"<div class='sm-card'>{ans.text}</div>", unsafe_allow_html=True)
    st.caption(f"Uncertainty: {ans.uncertainty or 'n/a'} · question-term coverage {ans.coverage:.0%} · retrieval {res.timings.get('total_s', 0) * 1000:.0f} ms")
    if ans.citations:
        st.markdown("##### Citations")
        for c in ans.citations:
            with st.expander(f"[{c['label']}] {c['document_title']} · {c['publication_date'] or 'undated'} · {c['source_name']}"):
                st.markdown(f"<div class='sm-ev'>{c['excerpt']}</div>", unsafe_allow_html=True)
                st.caption(f"document {c['document_id']} · chunk {c['chunk_id']} · page {c['page']} · URL: {c['source_url'] or 'n/a'}")
                if st.button("Open full document", key=f"open_{tag}_{c['label']}"):
                    st.session_state["open_doc"] = (c["document_id"], c["excerpt"])
    t1, t2, t3 = st.tabs(["Entities", "Graph relationships", "Contradicting / mitigating evidence"])
    with t1:
        show_df(st, pd.DataFrame(ans.entities)) if ans.entities else st.write("None")
    with t2:
        show_df(st, pd.DataFrame(ans.relationships)[["source", "relation", "target", "kind", "document_id", "evidence"]]) if ans.relationships else st.write("No graph relationships for this mode/question.")
    with t3:
        for c in ans.contradictory_evidence:
            st.markdown(f"<div class='sm-warn'><b>{c['document_title']}</b> ({c['date']}, {c['document_id']})<br>{c['text']}</div>", unsafe_allow_html=True)
        if not ans.contradictory_evidence:
            st.write("No contradicting reports found for these entities/event types.")
    with st.expander("Limitations"):
        for l in ans.limitations:
            st.write("• " + l)


if st.button("Search", type="primary") and question.strip():
    modes = MODES if compare else (mode,)
    results = {}
    for m in modes:
        res = svc.retrieval.retrieve(question, m, k, filters or None)
        results[m] = (svc.answers.generate(question, res, use_llm), res)
        svc.db.execute("INSERT INTO research_history(created_at, question, mode, answer_json) VALUES(datetime('now'),?,?,?)", (question, m, dumps(results[m][0].to_dict())))
    st.session_state["ra_results"] = results
results = st.session_state.get("ra_results")
if results:
    if len(results) > 1:
        tabs = st.tabs([MODE_LABELS[m] for m in results])
        for t, (m, (a, r)) in zip(tabs, results.items()):
            with t:
                render(a, r, m)
        st.markdown("##### Retrieved document order per mode")
        show_df(st, pd.DataFrame({MODE_LABELS[m]: pd.Series(r.doc_ids[:8]) for m, (a, r) in results.items()}))
    else:
        (m, (a, r)), = results.items()
        render(a, r, m)
if st.session_state.get("open_doc"):
    st.divider()
    show_document(svc, *st.session_state["open_doc"], key="ra_doc")
with st.expander("Question history"):
    show_df(st, pd.DataFrame(svc.db.query("SELECT created_at, mode, question FROM research_history ORDER BY id DESC LIMIT 25")))
