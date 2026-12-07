import pandas as pd
import streamlit as st

from evaluation.evaluation_report import load_results, review_summary, save_review, table_by_mode, write_report
from evaluation.run_comparison import run_comparison
from retrieval.retrieval_pipeline import MODE_LABELS
from ui import need_data, setup
from visualization.theme import plotly_layout, show_df, show_fig

svc = setup("Model Evaluation")
st.header("Model Evaluation")
if not need_data(svc, "evaluation"):
    st.stop()
st.write("Compares **Vector RAG**, **Hybrid RAG** and **Graph-enhanced RAG** on 40 benchmark questions. Ground truth comes from the synthetic-corpus generator; "
         "all numbers below are produced by running the benchmark - nothing is hard-coded.")
if not (svc.paths.sample_corpus / "ground_truth.json").exists():
    st.warning("The benchmark needs the synthetic demo corpus (ground_truth.json). Load it from the Home page first.")
    st.stop()
use_llm = st.checkbox("Generate answers with the local LLM when ready (slow: 120 answers)", value=False)
if st.button("Run evaluation", type="primary"):
    bar = st.progress(0.0)
    res = run_comparison(svc, use_llm=use_llm, progress=lambda f, m: bar.progress(min(1.0, f), text=m))
    write_report(svc, res)
    bar.empty()
res = load_results(svc)
if not res:
    st.info("No evaluation run yet.")
    st.stop()
st.caption(f"Embedding backend: {res['embedding_backend']} · vector store: {res['vector_store']} · answers: {res['generation']} · peak Python memory per mode (MB): {res['peak_python_memory_mb']}")
t = table_by_mode(res)
show_df(st, t.reset_index())
import plotly.express as px
core = t[["P@5", "R@5", "MRR", "EvCov@5"]].reset_index().melt(id_vars="mode")
show_fig(st, plotly_layout(px.bar(core, x="variable", y="value", color="mode", barmode="group"), 320, "Retrieval quality by mode"), "rq")
st.caption("*Faithful* is a lexical proxy; *Refusal✓* = share of unanswerable questions correctly refused.")
st.subheader("By question type (Recall@5)")
bt = pd.DataFrame(res["by_type"]).pivot(index="type", columns="mode", values="recall@5").round(3)
show_df(st, bt.reset_index())
gv = pd.DataFrame(res["graph_vs_hybrid"])
st.subheader("Does graph-enhanced retrieval help?")
st.write(gv.graph_vs_hybrid.value_counts().to_dict())
show_df(st, gv[gv.graph_vs_hybrid == "worse"].round(3))
st.caption("Rows above are questions where graph-enhanced retrieval did NOT beat hybrid.")
st.subheader("Per-question results")
rows = pd.DataFrame(res["rows"])
mode_f = st.multiselect("Mode", list(MODE_LABELS), default=list(MODE_LABELS))
show_df(st, rows[rows["mode"].isin(mode_f)][["question_id", "type", "mode", "precision@5", "recall@5", "mrr", "evidence_coverage@5", "faithfulness", "correct_refusal", "retrieval_latency_ms"]].round(3))
st.subheader("Topic detection")
topics = pd.DataFrame(svc.db.query("SELECT t.topic_id, t.label, COUNT(dt.document_id) documents FROM topics t LEFT JOIN doc_topics dt USING(topic_id) GROUP BY t.topic_id"))
show_df(st, topics)
st.subheader("Human review (answer quality)")
st.caption("Automatic metrics cannot judge everything. Rate an answer 1-5 (5 = correct, complete, properly cited).")
qid = st.selectbox("Question", sorted(rows.question_id.unique()))
rm = st.selectbox("Mode", list(MODE_LABELS), format_func=lambda m: MODE_LABELS[m], key="rm")
rating = st.slider("Rating", 1, 5, 3)
notes = st.text_input("Notes")
if st.button("Save review"):
    save_review(svc.db, qid, rm, rating, notes)
    st.success("Saved.")
show_df(st, review_summary(svc.db))
st.subheader("Limitations")
st.markdown("- Small synthetic corpus authored with the benchmark → shows *relative* behaviour of methods, not real-world accuracy.\n- Rule-based extraction; duplicates and negation handled heuristically.\n"
            "- Lexical faithfulness proxy; use human review.\n- Latency/memory measured on this machine only.")
