"""Evidence-grounded answers. LLM (Ollama) when available, extractive fallback otherwise - the method used is always
recorded in `generation_method`. Citations are rebuilt from stored chunks and audited; unknown markers are removed."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from config import Settings
from database.sqlite_manager import Database
from intelligence.contradiction_analysis import counter_evidence
from llm.fallback_generator import LABEL, extractive_answer
from llm.model_manager import ModelManager
from llm.prompt_templates import SYSTEM_ANSWER, answer_prompt
from nlp.event_extraction import find_triggers
from retrieval.bm25_retriever import stem
from retrieval.citation_manager import CitationManager, content_tokens
from retrieval.retrieval_pipeline import MODE_LABELS, RetrievalResult

INSUFFICIENT = "Insufficient evidence in the corpus to answer this question."


@dataclass
class Answer:
    question: str
    mode: str
    text: str
    generation_method: str
    sufficient_evidence: bool
    citations: list[dict] = field(default_factory=list)
    entities: list[dict] = field(default_factory=list)
    relationships: list[dict] = field(default_factory=list)
    contradictory_evidence: list[dict] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    uncertainty: str = ""
    coverage: float = 0.0
    timings: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def query_coverage(question: str, chunks: list[dict]) -> float:
    """Share of the question's content terms (stemmed) that appear anywhere in the retrieved evidence."""
    q = {stem(t) for t in content_tokens(question)}
    if not q:
        return 0.0
    ev = {stem(t) for c in chunks for t in content_tokens(c["text"])}
    return len(q & ev) / len(q)


def specific_terms(question: str) -> list[str]:
    """Terms that must exist in the corpus for an answer to be possible: capitalised names (not the first word) and numbers/years."""
    toks = re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", question)
    out = []
    for i, t in enumerate(toks):
        t = re.sub(r"'s$", "", t)
        if re.fullmatch(r"\d{4}", t) or (i > 0 and t[:1].isupper() and len(t) > 2 and not t.isupper()) or (t.isupper() and len(t) >= 3 and not t.isdigit()):
            out.append(t.lower())
    return out


class AnswerGenerator:
    def __init__(self, db: Database, settings: Settings, models: ModelManager):
        self.db, self.settings, self.models = db, settings, models
        self.citations = CitationManager(db)

    def generate(self, question: str, res: RetrievalResult, use_llm: bool = True) -> Answer:
        s = self.settings
        chunks = res.chunks[: s.top_k]
        cov = query_coverage(question, chunks)
        ans = Answer(question, res.mode, "", "", True, entities=res.entities[:15], relationships=res.relationships[:15],
                     coverage=round(cov, 2), timings=dict(res.timings))
        missing = [t for t in specific_terms(question)
                   if not self.db.query_one("SELECT 1 FROM chunks WHERE lower(text) LIKE ? LIMIT 1", (f"%{t}%",))]
        if missing:
            ans.text, ans.generation_method, ans.sufficient_evidence = INSUFFICIENT, "rule:insufficient-evidence", False
            ans.limitations = [f"The corpus never mentions: {', '.join(missing)}. Nothing was inferred or fabricated."]
            ans.uncertainty = "High - the question refers to things absent from the corpus."
            return ans
        if not chunks or cov < s.min_evidence_coverage:
            ans.text, ans.generation_method, ans.sufficient_evidence = INSUFFICIENT, "rule:insufficient-evidence", False
            ans.limitations = [f"Only {cov:.0%} of the question's key terms occur in the best-matching passages (threshold {s.min_evidence_coverage:.0%}).",
                               "The corpus may not cover this topic; no answer was fabricated."]
            ans.uncertainty = "High - evidence is missing."
            return ans
        evidence: dict[str, object] = {}
        triples = []
        for i, c in enumerate(chunks, 1):
            cit = self.citations.build(f"C{i}", c["chunk_id"], c.get("excerpt"), question)
            if cit:
                evidence[cit.label] = cit
                triples.append((cit.label, f"{cit.document_title}, {cit.publication_date or 'undated'}", c["text"]))
        facts = [f"{r['source']} {r['relation']} {r['target']} ({r['kind']}; doc {r['document_id']})" for r in res.relationships[:12]]
        text, method = "", ""
        if use_llm:
            out = self.models.generate(SYSTEM_ANSWER, answer_prompt(question, triples, facts))
            if out and out[0].strip():
                raw = out[0].strip()
                if raw.upper().startswith("INSUFFICIENT"):
                    ans.text, ans.generation_method, ans.sufficient_evidence = INSUFFICIENT, f"ollama:{out[1]['model']}", False
                    ans.uncertainty = "The model judged the retrieved evidence insufficient."
                    ans.timings["llm_s"] = out[1]["seconds"]
                    return ans
                audit = self.citations.audit(raw, evidence)
                for bad in audit["unknown"] + audit["invalid"]:
                    raw = raw.replace(f"[{bad}]", "")
                text, method = raw, f"ollama:{out[1]['model']}"
                ans.timings["llm_s"] = out[1]["seconds"]
                if audit["unknown"] or audit["invalid"]:
                    ans.limitations.append(f"Removed {len(audit['unknown']) + len(audit['invalid'])} citation marker(s) that did not map to retrieved evidence.")
        if not text:
            text = extractive_answer(question, triples)
            method = LABEL
        if not text:
            ans.text, ans.generation_method, ans.sufficient_evidence = INSUFFICIENT, "rule:insufficient-evidence", False
            return ans
        ans.text, ans.generation_method = text, method
        used = set(self.citations.markers(text)) or set(evidence)
        ans.citations = [evidence[l].to_dict() for l in evidence if l in used and self.citations.is_valid(evidence[l])]
        types = [t for t, _, _ in find_triggers(question)] or None
        doc_ids = {c["meta"]["document_id"] for c in chunks}
        ent_ids = [e["entity_id"] for e in res.entities[:6] if e.get("distance") in (0, None)]
        ans.contradictory_evidence = counter_evidence(self.db, types, ent_ids or None, exclude_docs=doc_ids)[:5]
        srcs = {c["meta"].get("source_name") for c in chunks}
        ans.limitations += [f"Mode: {MODE_LABELS[res.mode]}. Answer rests on {len(doc_ids)} document(s) from {len(srcs)} source(s).",
                            "Relationships come from rule-based extraction; association is not causation."]
        if method == LABEL:
            ans.limitations.append("No local LLM was used: this is a sentence-level extract of the retrieved passages, not a synthesis.")
        if len(srcs) < 2:
            ans.limitations.append("Single-source evidence: treat with caution.")
        ans.uncertainty = ("Low-moderate" if len(srcs) >= 3 and not ans.contradictory_evidence else
                           "Moderate" if len(srcs) >= 2 else "High") + (" - contradicting reports exist (see below)." if ans.contradictory_evidence else ".")
        return ans
