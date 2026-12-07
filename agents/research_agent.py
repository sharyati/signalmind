from __future__ import annotations

from agents.base_agent import BaseAgent


class ResearchAgent(BaseAgent):
    name = "Research Agent"
    task = "Understand the question, retrieve evidence passages and identify relevant entities"
    state_keys = ("retrieval",)

    def cache_key(self, state):
        self.ctx.retrieval.bm25._ensure()
        return json.dumps([state["question"], state["mode"], self.ctx.settings.top_k, self.ctx.retrieval.bm25._sig])

    def execute(self, state):
        res = self.ctx.retrieval.retrieve(state["question"], state["mode"], self.ctx.settings.top_k)
        state["retrieval"] = res
        evidence = [{"chunk_id": c["chunk_id"], "document_id": c["meta"]["document_id"], "title": c["meta"].get("document_title"),
                     "score": round(c["score"], 4), "excerpt": c["excerpt"]} for c in res.chunks]
        return ({"n_chunks": len(res.chunks), "documents": res.doc_ids, "entities": [e["label"] for e in res.entities[:12]],
                 "evidence": evidence, "timings_ms": {k: round(v * 1000, 1) for k, v in res.timings.items()}},
                [c["chunk_id"] for c in res.chunks])


import json  # noqa: E402  (kept at bottom to keep the class readable)
