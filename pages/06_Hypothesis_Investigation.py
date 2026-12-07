import pandas as pd
import streamlit as st

from prediction.emerging_signals import load_signals
from ui import need_data, setup, show_document
from visualization.theme import STRENGTH_COLOR, badge, show_df

svc = setup("Hypothesis Investigation")
st.header("Hypothesis Investigation")
if not need_data(svc, "hypotheses"):
    st.stop()
st.markdown('<div class="sm-warn"><b>Research leads, not facts.</b> “Evidence strength” (0-100) is a transparent weighted score of source count, diversity, relevance, dating, extraction quality and contradictions. It is <b>not</b> a probability that anything will happen.</div>', unsafe_allow_html=True)
hyps = svc.hypotheses.list()
if st.button("Regenerate hypotheses from current signals (keeps your decisions & notes)"):
    from intelligence.hypothesis_engine import generate_hypotheses
    svc.hypotheses.delete_all_unreviewed()
    new = generate_hypotheses(svc.db, svc.graph(), load_signals(svc.db), svc.settings, svc.models if svc.models.status()["ready"] else None)
    for h in new:
        svc.hypotheses.save(h)
    st.rerun()
if not hyps:
    st.info("No hypotheses yet: they need at least one emerging/anomalous event-frequency signal. Run the pipeline first.")
    st.stop()
flt = st.multiselect("Status", ["new", "accepted", "rejected", "inconclusive"], default=["new", "accepted", "inconclusive"])
for h in [x for x in hyps if x.get("status", "new") in flt]:
    head = f"{h['hypothesis_id']} · {h['title']}  —  strength {h['evidence_strength']} ({h['evidence_band']}) · {h.get('status', 'new')}"
    with st.expander(head):
        st.markdown(badge(f"evidence strength {h['evidence_strength']}", STRENGTH_COLOR[h["evidence_band"]]) + badge(h["generation_method"], "#94a3b8") + badge(h.get("status", "new"), "#22d3ee"), unsafe_allow_html=True)
        st.write(h["description"])
        a, b = st.columns(2)
        with a:
            st.markdown("**Score breakdown**")
            fb = h["evidence_breakdown"]
            show_df(st, pd.DataFrame([{"factor": k.replace("_", " "), "value": v, "weight": fb["weights"][k]} for k, v in fb["factors"].items()]))
            st.caption(h["uncertainty"])
        with b:
            st.markdown("**Related entities**")
            st.write(", ".join(f"{e['label']} ({e['type']})" for e in h["related_entities"]))
            st.markdown("**Event types**: " + ", ".join(t.replace("_", " ") for t in h["event_types"]))
            st.markdown(f"**Dates**: {h['relevant_dates']['first_evidence']} → {h['relevant_dates']['last_evidence']} (signals first detected {h['relevant_dates']['signals_first_detected']})")
        st.markdown("**Supporting evidence** (de-duplicated documents)")
        for e in h["supporting_evidence"]:
            st.markdown(f"<div class='sm-ev'>{e['text']}<br><small>{e['source_name']} · {e['document_id']} · {e['chunk_id']} · {e['date']} ({e['date_basis']} date) · confidence {e['confidence']}</small></div>", unsafe_allow_html=True)
        st.markdown("**Contradictory / mitigating evidence**")
        for c in h["contradictory_evidence"]:
            x = c["counter"]
            st.markdown(f"<div class='sm-warn'>{x['text']}<br><small>{x['source_name']} · {x['document_id']} · {x['date']}</small></div>", unsafe_allow_html=True)
        if not h["contradictory_evidence"]:
            st.write("None found.")
        if h["graph_paths"]:
            st.markdown("**Graph connections**")
            for p in h["graph_paths"]:
                st.write(" → ".join(f"{s['from']} —{s['relation']}→ {s['to']}" for s in p[:1]) + " …" if len(p) > 1 else f"{p[0]['from']} —{p[0]['relation']}→ {p[0]['to']}")
                for s in p:
                    st.caption(f"{s['from']} {s['relation']} {s['to']} · {s['kind']} · doc {s['document_id']}")
        st.markdown("**Possible consequences**")
        for c in h["potential_consequences"]:
            st.write(f"• {c['text']}  _({c['basis']})_")
        st.markdown("**Recommended research actions**")
        for a_ in h["recommended_research_actions"]:
            st.write("• " + a_)
        st.divider()
        notes = st.text_area("Investigator notes", value=h.get("notes", ""), key=f"n_{h['hypothesis_id']}")
        c1, c2, c3, c4 = st.columns(4)
        for col, (label, status) in zip((c1, c2, c3, c4), (("Accept for research", "accepted"), ("Reject", "rejected"), ("Mark inconclusive", "inconclusive"), ("Save notes only", h.get("status", "new")))):
            if col.button(label, key=f"{status}_{label}_{h['hypothesis_id']}"):
                svc.hypotheses.set_status(h["hypothesis_id"], status, notes)
                st.rerun()
        with st.expander("Open a supporting document"):
            d = st.selectbox("Document", h["source_document_ids"], key=f"d_{h['hypothesis_id']}")
            show_document(svc, d, key=f"hd_{h['hypothesis_id']}")
if len(hyps) > 1:
    st.subheader("Compare evidence")
    ids = st.multiselect("Pick two hypotheses", [h["hypothesis_id"] for h in hyps], max_selections=2)
    if len(ids) == 2:
        cols = st.columns(2)
        for col, i in zip(cols, ids):
            h = next(x for x in hyps if x["hypothesis_id"] == i)
            with col:
                st.markdown(f"**{h['title']}**")
                st.write({"strength": h["evidence_strength"], "supporting docs": len(h["source_document_ids"]), "contradicting": len(h["contradictory_evidence"]), **h["evidence_breakdown"]["factors"]})
