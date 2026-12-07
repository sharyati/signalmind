from __future__ import annotations

from collections import Counter

from agents.base_agent import BaseAgent


class GraphAgent(BaseAgent):
    name = "Knowledge Graph Agent"
    task = "Explore entity relationships, connected events and graph paths around the question"

    def execute(self, state):
        res = state["retrieval"]
        G = self.ctx.get_graph()
        if G is None:
            return {"_status": "degraded", "note": "Knowledge graph has not been built yet.", "relationships": [], "paths": [], "events": []}, []
        rels, paths, events = res.relationships, res.paths, res.events
        if res.mode != "graph":   # run the graph ranker only for this agent's analysis; the evidence list stays as retrieved
            g = self.ctx.retrieval.graph.retrieve(state["question"], self.ctx.settings.graph_depth, 20)
            rels, paths, events = g["relationships"], g["paths"], g["events"]
        state["graph"] = {"relationships": rels, "paths": paths, "events": events}
        types = Counter(e["event_type"] for e in events)
        dates = sorted(e["date"] for e in events if e.get("date"))
        out = {"relationships": [{k: r[k] for k in ("source", "relation", "target", "kind", "document_id", "chunk_id", "evidence", "timestamp", "confidence")} for r in rels[:15]],
               "paths": [[{"from": h["from_node"], "relation": h["relation"], "to": h["to_node"], "kind": h["kind"]} for h in p] for p in paths],
               "connected_events": dict(types), "event_date_range": [dates[0], dates[-1]] if dates else [],
               "n_documents": len({r["document_id"] for r in rels})}
        if not rels:
            out["_status"] = "degraded"
            out["note"] = "No graph relationships found for the entities/event types in this question."
        return out, [r["chunk_id"] for r in rels if r.get("chunk_id")][:20]
