from __future__ import annotations

from datetime import date

from agents.base_agent import BaseAgent

DISCLOSURE = ("These are orchestrated software roles that exchange structured data - not six independent AI models. "
              "At most one local-LLM call is made (Analyst Agent) and only when an Ollama model is ready; otherwise everything is rule-based/extractive.")


class ReportingAgent(BaseAgent):
    name = "Reporting Agent"
    task = "Assemble the final research report with evidence references, limitations and follow-ups"

    def execute(self, state):
        ans = state["answer"]
        L = [f"# Research report\n\n**Question:** {state['question']}  \n**Retrieval mode:** {ans.mode}  \n**Generated:** {date.today()}  \n**Answer method:** {ans.generation_method}\n",
             "## Answer\n", ans.text + "\n"]
        if ans.citations:
            L.append("## Evidence\n")
            for c in ans.citations:
                L.append(f"- **[{c['label']}]** {c['document_title']} ({c['document_id']}, {c['publication_date'] or 'undated'}, {c['source_name']}) - “{c['excerpt'][:240]}”")
        rels = state.get("graph", {}).get("relationships", [])
        if rels:
            L.append("\n## Knowledge-graph relationships\n")
            for r in rels[:8]:
                L.append(f"- {r['source']} **{r['relation']}** {r['target']} - {r['kind']} (doc {r['document_id']})")
        sigs = state.get("signals", [])
        if sigs:
            L.append("\n## Relevant signals\n")
            for s in sigs[:5]:
                L.append(f"- {s['subject_label']}: {s['classification'].replace('_', ' ')} (z={s['zscore'] and round(s['zscore'], 1)}, first detected {s.get('first_detected', s['detection_date'])})")
        hy = state.get("hypotheses", [])
        if hy:
            L.append("\n## Related hypotheses (research leads, not facts)\n")
            for h in hy:
                L.append(f"- {h['hypothesis_id']}: {h['title']} - evidence strength {h['evidence_strength']} ({h['evidence_band']})")
        if ans.contradictory_evidence:
            L.append("\n## Contradicting or mitigating evidence\n")
            for c in ans.contradictory_evidence:
                L.append(f"- {c['document_title']} ({c['date']}, {c['document_id']}): “{c['text'][:200]}”")
        ver = state["results"].get("Verification Agent")
        if ver and ver.output:
            L.append(f"\n## Verification\n\nVerdict: **{ver.output.get('verdict')}**.")
            for i in ver.output.get("issues", [])[:8]:
                L.append(f"- {i['type'].replace('_', ' ')}: {i['detail']}")
        L.append("\n## Limitations\n")
        L += [f"- {x}" for x in ans.limitations] or ["- None recorded."]
        failed = [r.agent for r in state["results"].values() if r.status in ("failed", "degraded")]
        if failed:
            L.append(f"- Agents with degraded/failed status: {', '.join(failed)}.")
        L.append(f"- {DISCLOSURE}")
        L.append("\n## Recommended follow-up\n")
        L += [f"- {a}" for a in (hy[0]["recommended_research_actions"] if hy else
                                 ["Read the cited documents in full.", "Look for primary sources behind each claim.", "Check contradicting reports before acting."])]
        report = "\n".join(L)
        state["report"] = report
        return {"report_markdown": report, "words": len(report.split())}, [c["chunk_id"] for c in ans.citations]
