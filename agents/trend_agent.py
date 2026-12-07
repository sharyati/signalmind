from __future__ import annotations

from agents.base_agent import BaseAgent
from nlp.event_extraction import find_triggers


class TrendAgent(BaseAgent):
    name = "Trend Detection Agent"
    task = "Compare recent and historical activity and surface relevant emerging signals"

    def execute(self, state):
        data = self.ctx.load_signals()
        sigs, meta = data["signals"], data["meta"]
        if meta.get("status") == "insufficient" or not sigs:
            return {"_status": "degraded", "note": meta.get("note") or "Insufficient historical data", "signals": []}, []
        q_types = {t for t, _, _ in find_triggers(state["question"])}
        ent_ids = {e["entity_id"] for e in state["retrieval"].entities} | {r["source"] for r in state.get("graph", {}).get("relationships", [])}
        names = {e["label"] for e in state["retrieval"].entities}
        rel = [s for s in sigs if s["signal_type"] not in ("new_relationship", "community_change")
               and (s["subject"] in q_types or s["subject"] in ent_ids or set(s["related_entities"]) & ent_ids or s["subject_label"] in names)]
        if not rel:
            rel = [s for s in sigs if s["classification"] == "emerging_signal" and s["signal_type"] == "event_frequency"][:4]
            note = "No signal matched the question's entities; showing the strongest corpus-wide event signals."
        else:
            note = ""
        state["signals"] = rel[:6]
        return ({"signals": [{"signal_id": s["signal_id"], "subject": s["subject_label"], "classification": s["classification"], "zscore": s["zscore"],
                              "previous": round(s["previous_frequency"], 2), "current": round(s["current_frequency"], 2), "first_detected": s.get("first_detected"),
                              "docs": s["n_docs_recent"], "sources": s["n_sources_recent"], "explanation": s["explanation"]} for s in rel[:6]],
                 "note": note, "series_status": meta.get("status", "ok")},
                [e["chunk_id"] for s in rel[:6] for e in s["evidence"][:1]])
