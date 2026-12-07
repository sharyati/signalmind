from __future__ import annotations

from collections import Counter

from agents.base_agent import BaseAgent


class AnalystAgent(BaseAgent):
    name = "Analyst Agent"
    task = "Combine evidence from multiple sources, find common patterns and link relevant stored hypotheses"

    def execute(self, state):
        res = state["retrieval"]
        ans = self.ctx.answers.generate(state["question"], res, use_llm=True)   # the only LLM call in the workflow (if an LLM is ready)
        state["answer"] = ans
        docs = Counter()
        for c in res.chunks:
            docs[c["meta"].get("source_name")] += 1
        ents = Counter()
        for c in res.chunks:
            pass
        patterns = []
        by_doc_entities = self.ctx.db.query(
            "SELECT entity_id, COUNT(DISTINCT document_id) n FROM mentions WHERE document_id IN (%s) GROUP BY entity_id HAVING n >= 2 ORDER BY n DESC LIMIT 6"
            % ",".join("?" * max(1, len(res.doc_ids))), res.doc_ids or [""])
        for r in by_doc_entities:
            e = self.ctx.db.query_one("SELECT canonical_name, entity_type FROM entities WHERE entity_id=?", (r["entity_id"],))
            if e:
                patterns.append(f"{e['canonical_name']} ({e['entity_type']}) appears in {r['n']} of the {len(res.doc_ids)} retrieved documents.")
        if len(docs) > 1:
            patterns.append(f"Evidence spans {len(docs)} distinct sources: " + ", ".join(f"{s} ({n})" for s, n in docs.most_common(4)) + ".")
        ent_ids = {e["entity_id"] for e in res.entities}
        hyps = [h for h in self.ctx.hypotheses.list() if ent_ids & {e["entity_id"] for e in h["related_entities"]}][:3]
        state["hypotheses"] = hyps
        out = {"answer": ans.to_dict(), "patterns": patterns,
               "related_hypotheses": [{"hypothesis_id": h["hypothesis_id"], "title": h["title"], "evidence_strength": h["evidence_strength"], "status": h.get("status", "new")} for h in hyps]}
        if not ans.sufficient_evidence:
            out["_status"] = "degraded"
        return out, [c["chunk_id"] for c in ans.citations]
