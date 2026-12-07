"""Hypothesis generation from emerging signals + graph + evidence + contradictions.
Pipeline: signals -> cluster by shared entities -> collect de-duplicated supporting evidence -> contradiction search ->
graph paths + explicit AFFECTS targets -> evidence-strength score -> title/description (LLM if available, else labelled template).
A hypothesis is a research lead. It is never presented as a verified fact or as a prediction."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import date

import pandas as pd

from config import Settings
from database.sqlite_manager import Database, loads
from intelligence.contradiction_analysis import counter_evidence, find_contradictions
from intelligence.evidence_assessment import assess, explain_uncertainty
from knowledge_graph.graph_explorer import find_paths
from llm.fallback_generator import TEMPLATE_LABEL
from llm.prompt_templates import SYSTEM_HYPOTHESIS, hypothesis_prompt
from llm.structured_output import extract_json, validate_keys
from prediction.temporal_features import doc_table

CONSEQUENCE_TEMPLATES = {
    "shortage": "Dependent products may face production or delivery constraints.",
    "delay": "Downstream delivery schedules may slip.",
    "production_disruption": "Output of dependent products may be reduced.",
    "price_increase": "Input costs may rise for downstream manufacturers.",
    "shipping_disruption": "Component and finished-goods transit times and logistics costs may rise.",
    "export_restriction": "Access to restricted inputs may tighten and prices may move.",
}
ACTIONS = [
    "Locate primary sources (company filings, regulator notices) for each supporting claim.",
    "Read the contradicting documents and decide whether they describe a different time, product or region.",
    "Check whether the supporting documents are independent or derive from the same original report.",
    "Monitor the listed entities over the next reporting periods and re-run the scan.",
]


def _union(groups: list[set]) -> list[set]:
    out: list[set] = []
    for g in groups:
        g = set(g)
        merged = [o for o in out if len(o & g) >= 2]
        for o in merged:
            g |= o; out.remove(o)
        out.append(g)
    return out


def _slug_types(types) -> str:
    return " / ".join(t.replace("_", " ") for t in types)


def generate_hypotheses(db: Database, G, signal_result: dict, settings: Settings, models=None, max_n: int = 6) -> list[dict]:
    sigs = [s for s in signal_result["signals"] if s["classification"] in ("emerging_signal", "statistical_anomaly")
            and s["signal_type"] == "event_frequency" and s["subject"] in {"shortage", "delay", "production_disruption", "price_increase",
                                                                           "shipping_disruption", "export_restriction"}]
    if not sigs:
        return []
    ent_type = {r["entity_id"]: r["entity_type"] for r in db.query("SELECT entity_id, entity_type FROM entities")}
    ent_label = {r["entity_id"]: r["canonical_name"] for r in db.query("SELECT entity_id, canonical_name FROM entities")}
    # cluster event-type signals that share >= 2 non-location entities
    core = {s["subject"]: {e for e in s["related_entities"] if ent_type.get(e) not in ("Location", None)} for s in sigs}
    clusters: list[dict] = []
    for s in sorted(sigs, key=lambda x: -(x["zscore"] or 0)):
        for c in clusters:
            if len(c["entities"] & core[s["subject"]]) >= 2:
                c["types"].append(s["subject"]); c["entities"] |= core[s["subject"]]; c["signals"].append(s); break
        else:
            clusters.append({"types": [s["subject"]], "entities": set(core[s["subject"]]), "signals": [s]})
    docs = doc_table(db, settings.dedup_similarity)
    dmeta = {r.document_id: r for r in docs.itertuples()}
    src_type = {r["document_id"]: r["source_type"] for r in db.query("SELECT document_id, source_type FROM documents")}
    evs = pd.DataFrame(db.query("SELECT * FROM events WHERE polarity='active'"))
    if evs.empty:
        return []
    evs = evs.astype(object).where(evs.notna(), None)
    hyps = []
    for c in sorted(clusters, key=lambda c: -sum((s["zscore"] or 0) for s in c["signals"]))[:max_n]:
        last = max(s["last_detected"] if "last_detected" in s else s["detection_date"] for s in c["signals"])
        first = min(s.get("first_detected", s["detection_date"]) for s in c["signals"])
        ent_cnt = Counter()
        for _, r in evs.iterrows():
            if r.event_type in c["types"] and (r.publication_date or "9999") <= last:
                for e in loads(r.involved_entities, []):
                    if e in c["entities"]:
                        ent_cnt[e] += 1
        core_ents = [e for e, _ in ent_cnt.most_common(6)]
        support, seen_docs = [], set()
        pool = evs[evs.event_type.isin(c["types"]) & (evs.publication_date <= last)].sort_values(["extraction_confidence", "publication_date"], ascending=[False, True])
        for _, r in pool.iterrows():
            ids = set(loads(r.involved_entities, []))
            if not (ids & set(core_ents)) or r.document_id in seen_docs or getattr(dmeta.get(r.document_id), "is_duplicate", False):
                continue
            seen_docs.add(r.document_id)
            d = db.query_one("SELECT document_title, source_name FROM documents WHERE document_id=?", (r.document_id,))
            support.append({"event_id": r.event_id, "event_type": r.event_type, "document_id": r.document_id, "chunk_id": r.chunk_id,
                            "document_title": d["document_title"], "source_name": d["source_name"], "source_type": src_type.get(r.document_id),
                            "date": r.event_date or r.publication_date, "date_basis": "event" if r.event_date else "publication",
                            "text": r.supporting_text, "confidence": r.extraction_confidence, "n_core_entities": len(ids & set(core_ents)),
                            "hedged": "hedged" in (r.method or "")})
            if len(support) >= 10:
                break
        support.sort(key=lambda e: e["date"] or "")
        contra_pairs = find_contradictions(db, c["types"], core_ents or None)
        contra = counter_evidence(db, c["types"], core_ents or None, exclude_docs=seen_docs)
        pair_docs = {p["counter"]["document_id"] for p in contra_pairs}
        contra_all = contra_pairs + [{"claim": None, "counter": x, "shared_entities": [], "reason": "Reports easing/adequacy for the same problem type and entities.", "event_type": x["event_type"]}
                                     for x in contra if x["document_id"] not in pair_docs]
        slope_pos = all((s.get("slope") or 0) > 0 for s in c["signals"])
        a = assess(support, contra_all, slope_pos)
        paths = []
        for i in range(min(3, len(core_ents))):
            for j in range(i + 1, min(3, len(core_ents))):
                paths += find_paths(G, core_ents[i], core_ents[j], 3, 1, {"MENTIONS", "RELATED_TO"}) if G is not None else []
        ev_ids = {e["event_id"] for e in support}
        affects = []
        if G is not None:
            for u, v, d in G.edges(data=True):
                if d["edge_type"] == "AFFECTS" and u in ev_ids:
                    affects.append({"target": G.nodes[v]["label"], "evidence": d["evidence_text"], "document_id": d["source_document_id"]})
        cons_seen, consequences = set(), []
        for x in affects:
            if x["target"] not in cons_seen:
                cons_seen.add(x["target"])
                consequences.append({"text": f"Reported to affect {x['target']}", "basis": "explicit statement in source", "evidence": x["evidence"], "document_id": x["document_id"]})
        for t in c["types"]:
            consequences.append({"text": CONSEQUENCE_TEMPLATES[t], "basis": "generic template (not evidence-specific)", "evidence": None, "document_id": None})
        labels = [ent_label[e] for e in core_ents[:4]]
        dates = sorted(e["date"] for e in support if e["date"])
        title = f"Rising {_slug_types(c['types'])} reports involving {', '.join(labels[:3])}"
        desc = (f"Between {dates[0] if dates else first} and {dates[-1] if dates else last}, {len({e['source_name'] for e in support})} independent source(s) "
                f"reported {_slug_types(c['types'])} in documents that mention {', '.join(labels)}. The frequency of these reports rose "
                f"anomalously in {len(c['signals'])} monitored series. This is an association observed in reported documents; the documents do not, "
                f"by themselves, establish a common cause.")
        method = TEMPLATE_LABEL
        if models is not None and support:
            payload = {"entities": labels, "event_types": c["types"], "n_independent_sources": len({e["source_name"] for e in support}),
                       "date_range": [dates[0], dates[-1]] if dates else [], "causal_link_reported": any(r.get("edge_type") == "CAUSED_BY" for r in []),
                       "evidence": [e["text"][:220] for e in support[:4]], "n_contradicting_documents": len(contra_all)}
            out = models.generate(SYSTEM_HYPOTHESIS, hypothesis_prompt(json.dumps(payload)), json_mode=True)
            obj = extract_json(out[0]) if out else None
            if validate_keys(obj, {"title": str, "description": str}) and len(obj["description"]) < 900:
                title, desc, method = obj["title"].strip(), obj["description"].strip(), f"ollama:{out[1]['model']}"
        pub_share = sum(e["date_basis"] == "publication" for e in support) / max(1, len(support))
        hid = "HYP-" + hashlib.sha1("|".join(sorted(c["types"]) + sorted(core_ents)).encode()).hexdigest()[:8]
        hyps.append({
            "hypothesis_id": hid, "title": title, "description": desc, "generation_method": method,
            "related_entities": [{"entity_id": e, "label": ent_label[e], "type": ent_type.get(e)} for e in core_ents],
            "event_types": c["types"],
            "related_events": [{"event_id": e["event_id"], "event_type": e["event_type"], "date": e["date"]} for e in support],
            "supporting_evidence": support, "contradictory_evidence": contra_all, "source_document_ids": sorted(seen_docs),
            "relevant_dates": {"first_evidence": dates[0] if dates else None, "last_evidence": dates[-1] if dates else None,
                               "signals_first_detected": first, "signals_last_detected": last},
            "graph_paths": [[{"from": h["from_node"], "relation": h["relation"], "to": h["to_node"], "kind": h["kind"], "evidence": h["evidence"][:200],
                              "document_id": h["document_id"]} for h in p] for p in paths[:4]],
            "detection_methodology": (f"{len(c['signals'])} event-frequency signal(s) (z-score >= {settings.zscore_threshold}, Isolation Forest, de-duplicated documents, "
                                      f"{settings.rolling_window}-period window) clustered by shared entities; evidence = rule-extracted active events involving core entities; "
                                      "contradictions = same event type + shared entity + opposite polarity."),
            "signals": [{"signal_id": s["signal_id"], "subject": s["subject"], "classification": s["classification"], "zscore": s["zscore"],
                         "first_detected": s.get("first_detected", s["detection_date"])} for s in c["signals"]],
            "evidence_strength": a["score"], "evidence_band": a["band"], "evidence_breakdown": a,
            "uncertainty": explain_uncertainty(a, len(contra_all), pub_share),
            "potential_consequences": consequences, "recommended_research_actions": ACTIONS,
            "status_note": "Hypothesis for investigation - not a verified fact or a prediction. Evidence-strength is not a probability."})
    return sorted(hyps, key=lambda h: -h["evidence_strength"])
