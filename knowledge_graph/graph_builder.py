"""Builds the typed, provenance-carrying NetworkX MultiDiGraph from the SQLite tables and (de)serialises it.

Edge sources
  stored    : relations table (explicit lexical patterns: MANUFACTURES, SUPPLIES, USES, LOCATED_IN, REPORTS, EXPERIENCES,
              AFFECTS, PARTICIPATES_IN, OCCURS_IN, CAUSED_BY)
  derived   : MENTIONS (document->entity), RELATED_TO (document->topic), PRECEDES (dated events sharing an entity),
              CONNECTED_TO (entities co-occurring in an event sentence - association ONLY)
Every edge: source_document_id, chunk_id, evidence_text, event_timestamp, timestamp_basis, extraction_confidence, method."""
from __future__ import annotations

import hashlib
import json
from datetime import timedelta
from itertools import combinations
from pathlib import Path

import networkx as nx

from database.sqlite_manager import Database, loads
from knowledge_graph.graph_schema import validate_edge
from nlp.date_utils import to_date


def _eid(*parts) -> str:
    return "EDG-" + hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:12]


def _snippet(text: str, start: int, end: int, width: int = 110) -> str:
    return ("…" if start > width else "") + text[max(0, start - width): end + width].strip() + ("…" if end + width < len(text) else "")


def build_graph(db: Database, max_precedes_gap_days: int = 60) -> nx.MultiDiGraph:
    G = nx.MultiDiGraph()
    stats = {"dropped_invalid": 0}
    for e in db.query("SELECT * FROM entities"):
        G.add_node(e["entity_id"], node_type=e["entity_type"], label=e["canonical_name"], aliases=loads(e["aliases"], []))
    docs = {d["document_id"]: d for d in db.query("SELECT * FROM documents WHERE processing_status='processed'")}
    for d in docs.values():
        G.add_node(d["document_id"], node_type="Document", label=d["document_title"], publication_date=d["publication_date"],
                   source=d["source_name"], category=d["document_category"], synthetic=bool(d["is_synthetic"]))
    events = {e["event_id"]: e for e in db.query("SELECT * FROM events")}
    for e in events.values():
        if e["document_id"] not in docs:
            continue
        G.add_node(e["event_id"], node_type="Event", label=f"{e['event_type'].replace('_', ' ')} ({e['event_date'] or e['publication_date'] or 'undated'})",
                   event_type=e["event_type"], event_date=e["event_date"], publication_date=e["publication_date"],
                   document_id=e["document_id"], polarity=e["polarity"], confidence=e["extraction_confidence"])
    topics = {t["topic_id"]: t for t in db.query("SELECT * FROM topics")}
    for t in topics.values():
        G.add_node(t["topic_id"], node_type="Topic", label=t["label"], keywords=loads(t["keywords"], []))

    def add_edge(src, etype, tgt, doc, chunk, evidence, ts, basis, conf, method):
        if src not in G or tgt not in G or not validate_edge(G.nodes[src]["node_type"], etype, G.nodes[tgt]["node_type"]):
            stats["dropped_invalid"] += 1
            return
        eid = _eid(src, etype, tgt, doc, evidence[:80])
        G.add_edge(src, tgt, key=eid, edge_id=eid, edge_type=etype, source_document_id=doc, chunk_id=chunk, evidence_text=evidence,
                   event_timestamp=ts, timestamp_basis=basis, extraction_confidence=float(conf), extraction_method=method)

    for r in db.query("SELECT * FROM relations"):
        if r["document_id"] in docs:
            add_edge(r["source_id"], r["edge_type"], r["target_id"], r["document_id"], r["chunk_id"], r["evidence_text"],
                     r["event_timestamp"], r["timestamp_basis"], r["confidence"], r["method"])
    # --- MENTIONS (first mention per document/entity is the evidence)
    chunk_text = {}
    seen = set()
    for m in db.query("SELECT m.*, c.text ctext FROM mentions m JOIN chunks c USING(chunk_id) ORDER BY m.id"):
        k = (m["document_id"], m["entity_id"])
        if k in seen or m["document_id"] not in docs:
            continue
        seen.add(k)
        add_edge(m["document_id"], "MENTIONS", m["entity_id"], m["document_id"], m["chunk_id"],
                 _snippet(m["ctext"], m["start"], m["end"]), docs[m["document_id"]]["publication_date"],
                 "publication" if docs[m["document_id"]]["publication_date"] else "unknown", m["confidence"], m["method"])
    # --- Document RELATED_TO Topic
    for r in db.query("SELECT * FROM doc_topics"):
        if r["document_id"] in docs and r["topic_id"] in topics:
            add_edge(r["document_id"], "RELATED_TO", r["topic_id"], r["document_id"], "", f"Assigned to topic cluster '{topics[r['topic_id']]['label']}'",
                     docs[r["document_id"]]["publication_date"], "publication", 0.5, "kmeans-tfidf")
    # --- CONNECTED_TO: association between entities co-occurring in the same event sentence
    for e in events.values():
        if e["document_id"] not in docs:
            continue
        ents = [x for x in loads(e["involved_entities"], []) if x in G and G.nodes[x]["node_type"] != "Location"][:6]
        for a, b in combinations(sorted(ents), 2):
            ts = e["event_date"] or e["publication_date"]
            add_edge(a, "CONNECTED_TO", b, e["document_id"], e["chunk_id"], e["supporting_text"], ts,
                     "event" if e["event_date"] else ("publication" if ts else "unknown"), 0.35, "sentence-cooccurrence")
    # --- PRECEDES: consecutive dated events that share an entity (temporal order only, never causation)
    by_entity: dict[str, list[dict]] = {}
    for e in events.values():
        if e["event_date"] and e["document_id"] in docs:
            for x in loads(e["involved_entities"], []):
                if x in G and G.nodes[x]["node_type"] in ("Company", "Organization", "Component", "Material"):
                    by_entity.setdefault(x, []).append(e)
    done = set()
    for ent, evs in by_entity.items():
        evs = sorted({e["event_id"]: e for e in evs}.values(), key=lambda z: (z["event_date"], z["event_id"]))
        for a, b in zip(evs, evs[1:]):
            da, db_ = to_date(a["event_date"]), to_date(b["event_date"])
            if a["event_id"] == b["event_id"] or (a["event_id"], b["event_id"]) in done or not da or not db_:
                continue
            if da < db_ <= da + timedelta(days=max_precedes_gap_days):
                done.add((a["event_id"], b["event_id"]))
                add_edge(a["event_id"], "PRECEDES", b["event_id"], b["document_id"], b["chunk_id"],
                         f"Both involve {G.nodes[ent]['label']}; dated {a['event_date']} then {b['event_date']}. Earlier: “{a['supporting_text'][:140]}” Later: “{b['supporting_text'][:140]}”",
                         b["event_date"], "event", 0.4, "temporal-ordering")
    G.graph["build_stats"] = stats
    return G


def save_graph(G: nx.MultiDiGraph, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    data = nx.node_link_data(G, edges="edges")
    Path(path).write_text(json.dumps(data, default=str))


def load_graph(path: Path) -> nx.MultiDiGraph | None:
    p = Path(path)
    if not p.exists():
        return None
    return nx.node_link_graph(json.loads(p.read_text()), edges="edges", multigraph=True, directed=True)
