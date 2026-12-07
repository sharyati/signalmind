import pandas as pd
import streamlit as st

from agents.agent_schemas import AGENT_ORDER
from agents.reporting_agent import DISCLOSURE
from database.agent_log_repository import AgentLogRepository
from retrieval.retrieval_pipeline import MODE_LABELS, MODES
from ui import need_data, setup
from visualization.theme import show_df

svc = setup("Multi-Agent Research")
st.header("Multi-Agent Research")
st.caption(DISCLOSURE)
if not need_data(svc, "agent research"):
    st.stop()
q = st.text_input("Research question", "Which industries might be affected if microcontroller shortages continue?")
mode = st.radio("Retrieval mode for the Research Agent", MODES, format_func=lambda m: MODE_LABELS[m], horizontal=True, index=2)
COL = {"ok": "#134e4a", "degraded": "#713f12", "failed": "#7f1d1d", "skipped": "#334155", None: "#1e293b"}


def dot(results: dict) -> str:
    nodes = "".join(f'"{a}" [style=filled, fillcolor="{COL[results[a]["status"] if a in results else None]}", fontcolor=white, shape=box, color="#22d3ee"];' for a in AGENT_ORDER)
    edges = " -> ".join(f'"{a}"' for a in AGENT_ORDER)
    return f'digraph {{ rankdir=LR; bgcolor="transparent"; node [fontname="Helvetica"]; edge [color="#22d3ee"]; "Question" [shape=oval, color="#a78bfa", fontcolor=white]; "Question" -> {edges} -> "Final report" ; "Final report" [shape=oval, color="#34d399", fontcolor=white]; {nodes} }}'


if st.button("Run research workflow", type="primary") and q.strip():
    bar = st.progress(0.0)
    out = svc.orchestrator().run(q, mode, progress=lambda f, m: bar.progress(min(1.0, f), text=m))
    bar.empty()
    st.session_state["ma_out"] = out
out = st.session_state.get("ma_out")
if out:
    results = {r["agent"]: r for r in out["results"]}
    st.graphviz_chart(dot(results))
    show_df(st, pd.DataFrame([{"agent": r["agent"], "task": r["task"], "status": r["status"], "seconds": r["duration_s"], "cached": r["from_cache"], "attempts": r["attempts"],
                               "evidence refs": len(r["evidence_refs"]), "error": r["error"]} for r in out["results"]]))
    for r in out["results"]:
        with st.expander(f"{r['agent']} · {r['status']} · {r['duration_s']} s"):
            st.caption(f"Input: {r['input_summary']}")
            o = {k: v for k, v in r["output"].items() if k not in ("report_markdown", "answer")}
            st.json(o, expanded=False)
            if r["evidence_refs"]:
                st.caption("Evidence refs: " + ", ".join(r["evidence_refs"][:12]))
    st.subheader("Final research report")
    st.markdown(out["report"])
    st.download_button("Download report (.md)", out["report"], file_name=f"signalmind_report_{out['run_id']}.md")
st.subheader("Audit log")
logs = AgentLogRepository(svc.db)
runs = logs.recent_runs()
if runs:
    pick = st.selectbox("Past run", [r["run_id"] for r in runs], format_func=lambda i: f"{i} · {next(r['started_at'] for r in runs if r['run_id'] == i)}")
    show_df(st, pd.DataFrame([{k: r[k] for k in ("agent_name", "task", "input_summary", "status", "duration_s", "started_at")} | {"evidence_refs": len(r["evidence_refs"])} for r in logs.run(pick)]))
