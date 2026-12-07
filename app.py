"""SIGNALMIND - home / launcher. Run with:  streamlit run app.py"""
import streamlit as st

from ui import link, pipeline_controls, setup
from visualization.theme import kpis
from visualization.dashboard import counts

svc = setup("Home")
st.subheader("Welcome")
st.write("SignalMind ingests documents, extracts entities, events and relationships, builds a temporal knowledge graph, detects unusual "
         "changes over time, and turns them into **evidence-backed hypotheses** - all locally, with no paid API.")
c = counts(svc.db)
kpis(st, [("Documents", c["documents"]), ("Processed", c["processed"]), ("Entities", c["entities"]), ("Events", c["events"]), ("Signals", c["signals"]), ("Hypotheses", c["hypotheses"])], highlight=("Signals",))
if c["processed"] == 0:
    st.markdown("**Get started:** load the synthetic demo corpus (55 clearly marked fictional documents) or upload your own on the *Document Intelligence* page.")
pipeline_controls(svc, "home")
st.markdown("### Where to go next")
cols = st.columns(3)
with cols[0]:
    link("Intelligence Overview", "pages/01_Intelligence_Overview.py"); link("Document Intelligence", "pages/02_Document_Intelligence.py"); link("Knowledge Explorer", "pages/03_Knowledge_Explorer.py")
with cols[1]:
    link("Research Assistant", "pages/04_Research_Assistant.py"); link("Emerging Signals", "pages/05_Emerging_Signals.py"); link("Hypothesis Investigation", "pages/06_Hypothesis_Investigation.py")
with cols[2]:
    link("Multi-Agent Research", "pages/07_Multi_Agent_Research.py"); link("Model Evaluation", "pages/08_Model_Evaluation.py"); link("Settings and About", "pages/09_Settings.py")
st.markdown('<div class="sm-note">Signals and hypotheses describe patterns in <b>reported documents</b>. A statistical anomaly is not proof of a future event, and an evidence-strength score is not a probability.</div>', unsafe_allow_html=True)
