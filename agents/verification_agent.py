from __future__ import annotations

import re

from agents.base_agent import BaseAgent
from nlp.text_cleaning import split_sentences
from retrieval.citation_manager import CitationManager, content_tokens

CAUSAL = re.compile(r"\b(caused?|causing|because(?: of)?|due to|led to|leading to|resulted in|resulting in|triggered|owing to)\b", re.I)


class VerificationAgent(BaseAgent):
    name = "Verification Agent"
    task = "Check claims against evidence, validate citations, flag unsupported causal claims and contradictions"

    def execute(self, state):
        ans = state["answer"]
        cm = CitationManager(self.ctx.db)
        issues, ok_sentences = [], 0
        if not ans.sufficient_evidence:
            return {"verdict": "no claims to verify (insufficient evidence)", "issues": [], "citations_checked": 0}, []
        by_label = {c["label"]: c for c in ans.citations}
        invalid = []
        for c in ans.citations:
            cit = cm.build(c["label"], c["chunk_id"], c["excerpt"])
            if cit is None or not cm.is_valid(cit):
                invalid.append(c["label"])
        for lab in invalid:
            issues.append({"type": "invalid_citation", "detail": f"{lab} does not match a stored passage."})
        sents = split_sentences(ans.text)
        causal_edges = {(r["source"], r["target"]) for r in state.get("graph", {}).get("relationships", []) if r["relation"] == "CAUSED_BY"}
        for s in sents:
            marks = cm.markers(s)
            if not marks:
                issues.append({"type": "uncited_sentence", "detail": s[:140]}); continue
            cited_text = " ".join(by_label[m]["excerpt"] for m in marks if m in by_label)
            toks = set(content_tokens(re.sub(r"\[C\d+\]", "", s)))
            overlap = len(toks & set(content_tokens(cited_text))) / max(1, len(toks))
            if overlap < 0.5:
                issues.append({"type": "weak_support", "detail": f"Only {overlap:.0%} of this sentence's terms occur in its cited passage: {s[:120]}"})
            else:
                ok_sentences += 1
            cm_ = CAUSAL.search(s)
            if cm_:
                tail = set(content_tokens(re.sub(r"\[C\d+\]", "", s[cm_.end():])))
                cited_causal = [x for x in split_sentences(cited_text) if CAUSAL.search(x)]
                supported = any(tail and len(tail & set(content_tokens(x))) / len(tail) >= 0.5 for x in cited_causal)
                if not supported and not causal_edges:
                    issues.append({"type": "unsupported_causal_claim", "detail": f"No cited sentence states this cause explicitly: {s[:120]}"})
        contra = ans.contradictory_evidence
        if contra:
            issues.append({"type": "contradicting_evidence", "detail": f"{len(contra)} document(s) report easing/adequacy on the same topic: " +
                           "; ".join(f"{c['document_title']} ({c['date']})" for c in contra[:3])})
        for h in state.get("hypotheses", []):
            if h["evidence_band"] == "weak" or len(h["source_document_ids"]) < 2:
                issues.append({"type": "weak_hypothesis", "detail": f"{h['hypothesis_id']} has weak evidence or a single source."})
        bad = [i for i in issues if i["type"] in ("invalid_citation", "unsupported_causal_claim", "weak_support", "uncited_sentence")]
        verdict = "verified against retrieved evidence" if not bad else ("partially verified" if ok_sentences else "not verified")
        return ({"verdict": verdict, "issues": issues, "supported_sentences": ok_sentences, "total_sentences": len(sents),
                 "citations_checked": len(ans.citations), "generation_method": ans.generation_method,
                 "_status": "ok" if not bad else "degraded"}, [c["chunk_id"] for c in ans.citations])
