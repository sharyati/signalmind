import pandas as pd
import streamlit as st

from prediction.emerging_signals import load_signals
from ui import need_data, setup, show_document
from visualization.signal_charts import detection_timeline, zscore_bars
from visualization.theme import CLASS_COLOR, badge, show_df, show_fig
from visualization.trend_charts import series_chart

svc = setup("Emerging Signals")
st.header("Emerging Signals")
if not need_data(svc, "signals"):
    st.stop()
data = load_signals(svc.db)
meta, sigs = data["meta"], data["signals"]
st.markdown("**Vocabulary:** *observed trend* → *statistical anomaly* → *emerging signal* (anomaly + several independent documents/sources). A hypothesis is built later; none of these is a verified outcome.")
if meta.get("status") == "insufficient":
    st.warning(meta["note"])
    st.stop()
st.caption(f"{meta.get('n_periods')} {meta.get('period_unit')}s of data · {meta.get('duplicates_collapsed', 0)} near-duplicate documents collapsed (similarity ≥ {meta.get('dedup_threshold')}) · {meta.get('isolation_forest', '')}")
if meta.get("timeline"):
    show_fig(st, detection_timeline(meta["timeline"]), "tl")
f1, f2 = st.columns(2)
classes = f1.multiselect("Classification", ["emerging_signal", "statistical_anomaly", "observed_trend"], default=["emerging_signal", "statistical_anomaly"])
stypes = f2.multiselect("Signal type", sorted({s["signal_type"] for s in sigs}), default=sorted({s["signal_type"] for s in sigs}))
view = [s for s in sigs if s["classification"] in classes and s["signal_type"] in stypes]
show_fig(st, zscore_bars(view), "zb")
df = pd.DataFrame([{"id": s["signal_id"], "class": s["classification"].replace("_", " "), "type": s["signal_type"], "subject": s["subject_label"][:60],
                    "baseline": round(s["previous_frequency"], 2), "recent": round(s["current_frequency"], 2),
                    "change": None if s["pct_change"] is None else f"{s['pct_change']:+.0%}", "z": None if s["zscore"] is None else round(s["zscore"], 1),
                    "anomaly score": None if s.get("anomaly_score") is None else round(s["anomaly_score"], 2), "docs": s["n_docs_recent"], "sources": s["n_sources_recent"],
                    "first detected": s.get("first_detected", s["detection_date"]), "active now": s.get("active_now")} for s in view])
show_df(st, df)
if view:
    pick = st.selectbox("Investigate a signal", range(len(view)), format_func=lambda i: f"{view[i]['classification'].replace('_', ' ')} · {view[i]['subject_label'][:70]}")
    s = view[pick]
    st.markdown(badge(s["classification"].replace("_", " "), CLASS_COLOR[s["classification"]]) + badge(f"dates: {s['date_basis']}", "#94a3b8"), unsafe_allow_html=True)
    st.write(s["explanation"])
    if s.get("series"):
        show_fig(st, series_chart(s["series"], s["rolling_mean"], s["rolling_std"], s["subject_label"], len(s["series"]) - s["window_periods"]), "sc")
    st.markdown("**Evidence**")
    for e in s["evidence"]:
        st.markdown(f"<div class='sm-ev'>{e['text']}<br><small>{e['document_id']} · {e['chunk_id']} · {e.get('date')}</small></div>", unsafe_allow_html=True)
    if s["related_entities"]:
        labels = {r["entity_id"]: r["canonical_name"] for r in svc.db.query("SELECT entity_id, canonical_name FROM entities")}
        st.caption("Related entities: " + ", ".join(labels.get(e, e) for e in s["related_entities"]))
    with st.expander("Related documents"):
        for d in s["related_documents"][:6]:
            show_document(svc, d, key=f"sd_{d}")
if meta.get("relationship_growth"):
    st.subheader("New relationships per period")
    import plotly.express as px
    from visualization.theme import plotly_layout
    g = pd.DataFrame(meta["relationship_growth"], columns=["period", "new relationships"]); g["period"] = g.period.str.split("/").str[0]
    show_fig(st, plotly_layout(px.bar(g, x="period", y="new relationships"), 260), "rg")
