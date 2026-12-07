"""Contradiction analysis (deterministic). Two events conflict when they have the same event type, share at least one
entity (or the requested entity filter), come from different documents, and have opposite polarity
(`active` reports of a problem vs `abating` reports: easing, resolved, adequate inventories, ...).
This detects reported disagreement between sources; it does NOT decide who is right."""
from __future__ import annotations

from database.sqlite_manager import Database, loads
from nlp.event_extraction import PROBLEM_TYPES


def _events(db: Database, event_types=None, entity_ids=None) -> list[dict]:
    rows = db.query("SELECT e.*, d.document_title, d.source_name FROM events e JOIN documents d USING(document_id) "
                    "WHERE e.event_type IN (%s)" % ",".join("?" * len(PROBLEM_TYPES)), sorted(PROBLEM_TYPES))
    out = []
    for r in rows:
        r["involved"] = set(loads(r["involved_entities"], []))
        if event_types and r["event_type"] not in event_types:
            continue
        if entity_ids and not (r["involved"] & set(entity_ids)):
            continue
        out.append(r)
    return out


def _brief(e: dict) -> dict:
    return {"event_id": e["event_id"], "event_type": e["event_type"], "document_id": e["document_id"], "chunk_id": e["chunk_id"],
            "document_title": e["document_title"], "source_name": e["source_name"],
            "date": e["event_date"] or e["publication_date"], "text": e["supporting_text"], "polarity": e["polarity"],
            "confidence": e["extraction_confidence"], "hedged": "hedged" in (e["method"] or "")}


def counter_evidence(db: Database, event_types=None, entity_ids=None, exclude_docs: set[str] | None = None) -> list[dict]:
    """All 'abating' reports about the same problem type/entities - the evidence an analyst should weigh against a hypothesis."""
    ex = exclude_docs or set()
    seen, out = set(), []
    for e in sorted(_events(db, event_types, entity_ids), key=lambda x: x["publication_date"] or ""):
        if e["polarity"] == "abating" and e["document_id"] not in ex and (e["document_id"], e["event_type"]) not in seen:
            seen.add((e["document_id"], e["event_type"]))
            out.append(_brief(e))
    return out


def find_contradictions(db: Database, event_types=None, entity_ids=None, max_pairs: int = 25) -> list[dict]:
    evs = _events(db, event_types, entity_ids)
    active = [e for e in evs if e["polarity"] == "active"]
    abating = [e for e in evs if e["polarity"] == "abating"]
    pairs = []
    for ab in abating:
        best = None
        for ac in active:
            if ac["event_type"] != ab["event_type"] or ac["document_id"] == ab["document_id"]:
                continue
            shared = ac["involved"] & ab["involved"]
            if not shared and not (entity_ids is None and not ac["involved"] and not ab["involved"]):
                continue
            # most recent active report that precedes (or equals) the abating report is the one being contradicted
            if (ac["publication_date"] or "") <= (ab["publication_date"] or "9999"):
                if best is None or (ac["publication_date"] or "") > (best[0]["publication_date"] or ""):
                    best = (ac, shared)
        if best:
            pairs.append({"event_type": ab["event_type"], "claim": _brief(best[0]), "counter": _brief(ab),
                          "shared_entities": sorted(best[1]),
                          "reason": f"Earlier report of active {ab['event_type'].replace('_', ' ')} vs a later report describing it as easing/resolved/adequate."})
    return pairs[:max_pairs]
