"""Evidence-strength score (0-100). NOT a probability of any real-world event and NOT calibrated against outcomes.
Weighted, documented factors (each 0-1):
  independent_sources  (0.30)  distinct source names among de-duplicated evidence documents: 1 source -> 0, 5+ -> 1
  source_diversity     (0.15)  distinct source types (news, analyst, wire, trade_association, ...): 1 -> 0, 4+ -> 1
  evidence_relevance   (0.20)  share of evidence sentences that name >= 2 of the hypothesis' core entities
  temporal_consistency (0.15)  share of evidence with a known date (event date or publication date), halved if the signal slope is not positive
  extraction_quality   (0.20)  mean rule-based extraction confidence of the evidence events
  contradiction_penalty(-0.25) contradicting documents / supporting documents (capped at 1)
Bands: < 35 weak, 35-60 moderate, >= 60 strong - descriptive labels for triage only."""
from __future__ import annotations

WEIGHTS = {"independent_sources": 0.30, "source_diversity": 0.15, "evidence_relevance": 0.20, "temporal_consistency": 0.15,
           "extraction_quality": 0.20, "contradiction_penalty": -0.25}


def assess(evidence: list[dict], contradictions: list[dict], slope_positive: bool = True) -> dict:
    n = len(evidence)
    if n == 0:
        return {"score": 0.0, "band": "weak", "factors": {k: 0.0 for k in WEIGHTS}, "weights": WEIGHTS, "n_evidence": 0}
    sources = {e["source_name"] for e in evidence}
    types = {e.get("source_type") for e in evidence if e.get("source_type")}
    f = {
        "independent_sources": min(1.0, (len(sources) - 1) / 4),
        "source_diversity": min(1.0, (len(types) - 1) / 3) if types else 0.0,
        "evidence_relevance": sum(1 for e in evidence if e.get("n_core_entities", 0) >= 2) / n,
        "temporal_consistency": (sum(1 for e in evidence if e.get("date")) / n) * (1.0 if slope_positive else 0.5),
        "extraction_quality": sum(e.get("confidence", 0) for e in evidence) / n,
        "contradiction_penalty": min(1.0, len({c["counter"]["document_id"] for c in contradictions}) / max(1, len({e["document_id"] for e in evidence}))),
    }
    score = max(0.0, min(100.0, 100 * sum(WEIGHTS[k] * v for k, v in f.items())))
    return {"score": round(score, 1), "band": "strong" if score >= 60 else "moderate" if score >= 35 else "weak",
            "factors": {k: round(v, 2) for k, v in f.items()}, "weights": WEIGHTS, "n_evidence": n}


def explain_uncertainty(a: dict, n_contra: int, date_basis_share: float, rule_based: bool = True) -> str:
    f, out = a["factors"], []
    if f["independent_sources"] < 0.5:
        out.append("few independent sources")
    if n_contra:
        out.append(f"{n_contra} document(s) report the opposite (easing / adequate / resolved)")
    if date_basis_share > 0.4:
        out.append(f"{date_basis_share:.0%} of evidence is dated by publication date because the text gives no event date")
    if f["extraction_quality"] < 0.7:
        out.append("moderate rule-based extraction confidence")
    if rule_based:
        out.append("events and relations come from rule-based extraction and may miss or mis-read sentences")
    out.append("document frequency reflects what was reported, not necessarily what happened")
    return "Uncertainty drivers: " + "; ".join(out) + "."
