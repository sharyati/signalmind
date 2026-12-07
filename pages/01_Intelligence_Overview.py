import streamlit as st

from ui import need_data, setup
from visualization import dashboard as D
from visualization.signal_charts import signal_distribution
from visualization.theme import kpis, show_df, show_fig
from prediction.emerging_signals import load_signals

svc = setup("Intelligence Overview")
st.header("Intelligence Overview")
if need_data(svc, "the overview"):
    c = D.counts(svc.db)
    G = svc.graph()
    kpis(st, [("Documents", c["documents"]), ("Entities", c["entities"]), ("Events", c["events"]), ("Graph nodes", G.number_of_nodes() if G else 0),
              ("Graph relationships", G.number_of_edges() if G else 0), ("Signals", c["signals"]), ("Active hypotheses", c["hypotheses"]), ("Processed", c["processed"])], highlight=("Signals", "Active hypotheses"))
    a, b = st.columns(2)
    with a:
        show_fig(st, D.ingestion_over_time(svc.db), "ing")
        show_fig(st, D.event_frequency(svc.db), "evf")
    with b:
        show_fig(st, D.entity_frequency(svc.db), "ent")
        show_fig(st, D.topic_trends(svc.db), "top")
    sig = load_signals(svc.db)
    a, b = st.columns(2)
    with a:
        st.markdown("##### Signal distribution")
        show_fig(st, signal_distribution(sig["signals"]), "sigd")
    with b:
        if G:
            fig, table = D.most_connected(G)
            show_fig(st, fig, "conn")
    if sig["meta"].get("status") == "insufficient":
        st.warning(sig["meta"]["note"])
