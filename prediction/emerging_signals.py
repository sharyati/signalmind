"""Early-warning signal detection.

Vocabulary (kept strictly separate everywhere in the product):
  observed trend      - positive slope / new relationship
  statistical anomaly - recent window is unusual vs the series' own baseline (z-score and/or Isolation Forest)
  emerging signal     - statistical anomaly AND >= min_signal_docs distinct (de-duplicated) documents AND >= min_independent_sources sources
  hypothesis          - built later by intelligence/hypothesis_engine.py;   verified outcome - never produced by this software."""
from __future__ import annotations

import hashlib
from collections import Counter

import networkx as nx
import pandas as pd

from config import Settings
from database.sqlite_manager import Database, dumps, loads
from knowledge_graph.graph_metrics import analysis_graph
from knowledge_graph.temporal_graph import filter_graph, first_seen_edges
from prediction.anomaly_detection import feature_matrix, isolation_scores
from prediction.signal_explanations import explain
from prediction.temporal_features import (_period, build_series, choose_freq, doc_table, entity_items, event_frame, topic_items)
from prediction.trend_analysis import INSUFFICIENT, analyze_series

REL_TYPES = {"SUPPLIES", "MANUFACTURES", "USES", "AFFECTS", "CAUSED_BY", "EXPERIENCES", "REPORTS", "LOCATED_IN"}


def _sid(kind: str, key: str) -> str:
    return "SIG-" + hashlib.sha1(f"{kind}|{key}".encode()).hexdigest()[:8]


def _label(db: Database, key: str, kind: str) -> str:
    if kind == "entity":
        r = db.query_one("SELECT canonical_name FROM entities WHERE entity_id=?", (key,))
        return r["canonical_name"] if r else key
    return key.replace("_", " ")


def _event_evidence(ev: pd.DataFrame, etype: str, lo, n: int = 3) -> tuple[list[dict], list[str], Counter]:
    sub = ev[(ev.event_type == etype) & (ev.polarity == "active") & (ev.pub >= lo)].sort_values("extraction_confidence", ascending=False)
    seen, evid, ents = set(), [], Counter()
    for _, r in sub.iterrows():
        for e in r.entities:
            ents[e] += 1
        if r.document_id in seen or len(evid) >= n:
            continue
        seen.add(r.document_id)
        evid.append({"chunk_id": r.chunk_id, "document_id": r.document_id, "date": r.event_date or r.publication_date, "text": r.supporting_text})
    return evid, sorted(sub.document_id.unique()), ents


def detect_signals(db: Database, G: nx.MultiDiGraph | None, settings: Settings, as_of: str | None = None, docs: pd.DataFrame | None = None) -> dict:
    """Signals as they would have looked on `as_of` (default: the latest document date). Only data published on/before
    `as_of` is used, so scanning many as-of dates is an honest back-test of the early-warning logic."""
    docs = (docs if docs is not None else doc_table(db, settings.dedup_similarity)).copy()
    cutoff = pd.Timestamp(as_of) if as_of else None
    if cutoff is not None:
        docs = docs[docs.pub <= cutoff]
    meta = {"status": "ok", "note": "", "freq": None, "n_periods": 0}
    if docs.empty or docs.pub.dropna().empty:
        return {"signals": [], "meta": {**meta, "status": "insufficient", "note": INSUFFICIENT + " (no dated documents)."}, "series": {}}
    freq = choose_freq(docs.pub)
    unit = "week" if freq == "W" else "month"
    pf = "W-SUN" if freq == "W" else "M"
    periods = pd.period_range(pd.Period(docs.pub.min(), pf), pd.Period(docs.pub.max(), pf))
    w, minp = settings.rolling_window, settings.min_periods
    meta.update(freq=freq, n_periods=len(periods), period_unit=unit, duplicates_collapsed=int(docs.is_duplicate.sum()),
                dedup_threshold=settings.dedup_similarity)
    if len(periods) < minp:
        return {"signals": [], "meta": {**meta, "status": "insufficient", "note": f"{INSUFFICIENT}: {len(periods)} {unit}s of data, need {minp}."}, "series": {}}
    lo_recent = periods[-w].start_time
    hi_recent = periods[-1].end_time
    ev = event_frame(db)
    if cutoff is not None and not ev.empty:
        ev = ev[(ev.pub <= cutoff)].copy()
        ev.loc[ev.evt > cutoff, "evt"] = pd.NaT
    kinds: dict[str, tuple] = {}
    if not ev.empty:
        e1 = ev[ev.polarity == "active"][["document_id", "event_type", "pub"]].drop_duplicates(["document_id", "event_type"])
        kinds["event_type"] = (build_series(e1, "event_type", "pub", docs, freq, periods), "publication")
        e2 = ev.dropna(subset=["evt"])[["document_id", "event_type", "evt"]].drop_duplicates(["document_id", "event_type", "evt"])
        e2["document_id"] = e2.document_id
        if len(e2):
            kinds["event_type_by_event_date"] = (build_series(e2, "event_type", "evt", docs, freq, None), "event")
    ent = entity_items(db)
    if cutoff is not None and not ent.empty:
        ent = ent[ent.pub <= cutoff]
    if not ent.empty:
        kinds["entity"] = (build_series(ent, "entity_id", "pub", docs, freq, periods), "publication")
    top = topic_items(db)
    if cutoff is not None and not top.empty:
        top = top[top.pub <= cutoff]
    if not top.empty:
        kinds["topic"] = (build_series(top, "topic_key", "pub", docs, freq, periods), "publication")

    # ---- trend statistics for every series
    results, series_map, rec_sources, rec_docs, kind_of = [], {}, {}, {}, {}
    for kind, ((counts, sources, idx, detail), basis) in kinds.items():
        if counts.empty:
            continue
        for key in counts.columns:
            if counts[key].sum() < 2:
                continue
            uid = f"{kind}::{key}"
            r = analyze_series(counts[key], uid, w, minp)
            results.append(r); series_map[uid] = counts[key]; kind_of[uid] = (kind, key, basis, detail, idx)
            kc = {"event_type": "event_type", "event_type_by_event_date": "event_type", "entity": "entity_id", "topic": "topic_key"}[kind]
            rec = detail[(detail[kc] == key) & (detail.period >= idx[-w])] if r.status == "ok" else detail.iloc[0:0]
            rec_docs[uid] = int(rec.document_id.nunique()); rec_sources[uid] = int(rec.source_name.nunique())
    X = feature_matrix(results, series_map, {k: float(v) for k, v in rec_sources.items()})
    iso = isolation_scores(X, settings.isolation_contamination, settings.random_seed)
    iso_note = "Isolation Forest not run (fewer than 8 comparable series)." if iso.empty else f"Isolation Forest over {len(X)} series."
    meta["isolation_forest"] = iso_note

    signals: list[dict] = []
    for r in results:
        if r.status != "ok" or r.recent_total < 2 or r.recent_mean <= r.baseline_mean:
            continue
        kind, key, basis, detail, idx = kind_of[r.key]
        score = float(iso.loc[r.key, "anomaly_score"]) if r.key in iso.index else None
        outlier = bool(iso.loc[r.key, "is_outlier"]) if r.key in iso.index else False
        anomaly = r.zscore >= settings.zscore_threshold or outlier
        trend = r.slope > 0 and r.slope_norm > 0.05
        if not (anomaly or trend):
            continue
        nd, ns = rec_docs[r.key], rec_sources[r.key]
        cls = "emerging_signal" if anomaly and nd >= settings.min_signal_docs and ns >= settings.min_independent_sources else (
            "statistical_anomaly" if anomaly else "observed_trend")
        stype = "new_entity" if kind == "entity" and r.new_topic else {"event_type": "event_frequency", "event_type_by_event_date": "event_frequency_by_event_date",
                                                                          "entity": "entity_frequency", "topic": "topic_frequency"}[kind]
        evid, rel_docs, ents = [], [], Counter()
        if kind.startswith("event_type"):
            evid, rel_docs, ents = _event_evidence(ev, key, lo_recent)
        elif kind == "entity":
            rows = db.query("SELECT m.chunk_id, m.document_id, m.start, m.end, c.text, d.publication_date FROM mentions m JOIN chunks c USING(chunk_id) "
                            "JOIN documents d USING(document_id) WHERE m.entity_id=? AND d.publication_date>=? ORDER BY d.publication_date", (key, str(lo_recent.date())))
            seenx = set()
            for m in rows:
                if m["document_id"] not in seenx:
                    seenx.add(m["document_id"])
                    if len(evid) < 3:
                        evid.append({"chunk_id": m["chunk_id"], "document_id": m["document_id"], "date": m["publication_date"], "text": m["text"][max(0, m["start"] - 120): m["end"] + 160].strip()})
            rel_docs = sorted(seenx)
            for e in ev.itertuples():
                if key in e.entities and e.pub >= lo_recent:
                    ents.update(x for x in e.entities if x != key)
        else:
            sub = detail[(detail.topic_key == key) & (detail.period >= idx[-w])] if "topic_key" in detail else detail.iloc[0:0]
            rel_docs = sorted(sub.document_id.unique())
            for d_ in rel_docs[:3]:
                row = db.query_one("SELECT c.chunk_id, c.text, d.publication_date FROM chunks c JOIN documents d USING(document_id) WHERE d.document_id=? ORDER BY c.chunk_index LIMIT 1", (d_,))
                if row:
                    evid.append({"chunk_id": row["chunk_id"], "document_id": d_, "date": row["publication_date"], "text": row["text"][:300]})
        top_ents = [e for e, _ in ents.most_common(6)]
        sig = {"signal_id": _sid(kind, key), "signal_type": stype, "classification": cls, "subject": key, "subject_label": _label(db, key, kind),
               "detection_date": str(min(hi_recent, cutoff).date() if cutoff is not None else hi_recent.date()), "previous_frequency": r.baseline_mean, "current_frequency": r.recent_mean,
               "pct_change": r.pct_change, "zscore": r.zscore, "anomaly_score": score, "slope": r.slope, "date_basis": basis,
               "n_docs_recent": nd, "n_sources_recent": ns, "window_periods": w, "period_unit": unit, "related_documents": rel_docs,
               "related_entities": top_ents, "evidence": evid, "series": [(str(p), int(v)) for p, v in series_map[r.key].items()],
               "rolling_mean": r.rolling_mean, "rolling_std": r.rolling_std}
        sig["explanation"] = explain(sig)
        signals.append(sig)

    # ---- new relationships in the recent window
    rel_growth = []
    if G is not None and cutoff is not None:
        G = filter_graph(G, date_to=str(cutoff.date()))
    if G is not None and G.number_of_edges():
        fs = first_seen_edges(G, REL_TYPES)
        if not fs.empty:
            fs = fs.dropna(subset=["first_seen"])
            fs["fs"] = pd.to_datetime(fs.first_seen)
            rel_growth = [(str(p), int(c)) for p, c in fs.groupby(_period(fs.fs, freq)).size().reindex(periods, fill_value=0).items()]
            new = fs[fs.fs >= lo_recent].sort_values("n_documents", ascending=False)
            for _, r in new.head(15).iterrows():
                ed = next((d for u, v, d in G.edges(data=True) if u == r.source and v == r.target and d["edge_type"] == r.edge_type), None)
                sources = {G.nodes[d_]["source"] for d_ in [ed["source_document_id"]] if d_ in G} if ed else set()
                cls = "observed_trend"
                signals.append({"signal_id": _sid("rel", f"{r.source}|{r.edge_type}|{r.target}"), "signal_type": "new_relationship",
                                "classification": cls, "subject": f"{r.source}|{r.edge_type}|{r.target}",
                                "subject_label": f"{r.source_label} {r.edge_type} {r.target_label}", "detection_date": str(min(hi_recent, cutoff).date() if cutoff is not None else hi_recent.date()),
                                "previous_frequency": 0.0, "current_frequency": float(r.n_documents), "pct_change": None, "zscore": None,
                                "anomaly_score": None, "slope": None, "date_basis": "event/publication (edge timestamp)", "n_docs_recent": int(r.n_documents),
                                "n_sources_recent": len(sources), "window_periods": w, "period_unit": unit,
                                "related_documents": [ed["source_document_id"]] if ed else [], "related_entities": [r.source, r.target] if not r.source.startswith("EVT") else [],
                                "evidence": [{"chunk_id": ed["chunk_id"], "document_id": ed["source_document_id"], "date": ed["event_timestamp"], "text": ed["evidence_text"][:300]}] if ed else [],
                                "detail": f"First reported {r.first_seen}; supported by {r.n_documents} document(s).", "series": [], "rolling_mean": [], "rolling_std": []})
                signals[-1]["explanation"] = explain(signals[-1])
        # ---- community change: communities that did not exist before the recent window
        try:
            before = filter_graph(G, date_to=str(lo_recent.date() - pd.Timedelta(days=1)))
            Hb, Ha = analysis_graph(before, include_events=False), analysis_graph(G, include_events=False)
            if Hb.number_of_edges() and Ha.number_of_edges():
                cb = [set(c) for c in nx.community.greedy_modularity_communities(Hb)]
                for c in nx.community.greedy_modularity_communities(Ha):
                    c = set(c)
                    if len(c) >= 3 and max((len(c & b) / len(c | b) for b in cb), default=0) < 0.5:
                        labels = sorted(G.nodes[n]["label"] for n in c)[:8]
                        signals.append({"signal_id": _sid("comm", ",".join(sorted(c))), "signal_type": "community_change", "classification": "observed_trend",
                                        "subject": "community", "subject_label": "Re-grouped entities: " + ", ".join(labels), "detection_date": str(min(hi_recent, cutoff).date() if cutoff is not None else hi_recent.date()),
                                        "previous_frequency": 0.0, "current_frequency": float(len(c)), "pct_change": None, "zscore": None, "anomaly_score": None,
                                        "slope": None, "date_basis": "edge timestamps", "n_docs_recent": 0, "n_sources_recent": 0, "window_periods": w, "period_unit": unit,
                                        "related_documents": [], "related_entities": sorted(c)[:8], "evidence": [], "series": [], "rolling_mean": [], "rolling_std": [],
                                        "detail": f"A group of {len(c)} entities that were not grouped together before {lo_recent.date()}."})
                        signals[-1]["explanation"] = explain(signals[-1])
        except Exception as exc:  # community detection is best-effort
            meta["community_note"] = f"skipped: {exc}"
    order = {"emerging_signal": 0, "statistical_anomaly": 1, "observed_trend": 2}
    signals.sort(key=lambda s: (order[s["classification"]], -(s["zscore"] or 0)))
    meta["relationship_growth"] = rel_growth
    return {"signals": signals, "meta": meta, "series": {k: [(str(p), int(v)) for p, v in s.items()] for k, s in series_map.items() if k.startswith("event_type::")}}


def scan_history(db: Database, G, settings: Settings) -> dict:
    """Back-test: run detection as of every period end (once enough history exists) and merge by signal id.
    Each merged signal keeps its PEAK version plus first/last detection dates and whether it is still active at the latest date."""
    docs = doc_table(db, settings.dedup_similarity)
    if docs.empty or docs.pub.dropna().empty:
        return detect_signals(db, G, settings)
    freq = choose_freq(docs.pub)
    pf = "W-SUN" if freq == "W" else "M"
    periods = pd.period_range(pd.Period(docs.pub.min(), pf), pd.Period(docs.pub.max(), pf))
    latest = detect_signals(db, G, settings, docs=docs)
    if latest["meta"].get("status") != "ok":
        return latest
    rank = {"emerging_signal": 0, "statistical_anomaly": 1, "observed_trend": 2}
    merged: dict[str, dict] = {}
    timeline = []
    for p in periods[settings.min_periods:]:
        as_of = str(min(p.end_time, docs.pub.max()).date())
        res = detect_signals(db, G, settings, as_of=as_of, docs=docs)
        timeline.append({"as_of": as_of, "emerging": sum(s["classification"] == "emerging_signal" for s in res["signals"]),
                         "anomalies": sum(s["classification"] == "statistical_anomaly" for s in res["signals"])})
        for sg in res["signals"]:
            if sg["classification"] == "observed_trend" and sg["signal_type"] in ("new_relationship", "community_change"):
                continue   # relationship/community changes are shown for the latest date only
            cur = merged.get(sg["signal_id"])
            sg = dict(sg, first_detected=as_of, last_detected=as_of, detected_as_of=as_of)
            if cur is None:
                merged[sg["signal_id"]] = sg
            else:
                first = cur["first_detected"]
                better = (rank[sg["classification"]], -(sg["zscore"] or 0)) < (rank[cur["classification"]], -(cur["zscore"] or 0))
                keep = sg if better else cur
                keep["first_detected"], keep["last_detected"] = first, as_of
                merged[sg["signal_id"]] = keep
    latest_ids = {s["signal_id"] for s in latest["signals"]}
    for sg in merged.values():
        sg["active_now"] = sg["signal_id"] in latest_ids
    out = [s for s in latest["signals"] if s["signal_type"] in ("new_relationship", "community_change")] + list(merged.values())
    out.sort(key=lambda s: (rank[s["classification"]], -(s["zscore"] or 0)))
    meta = {**latest["meta"], "scan": "historical back-test: signals re-computed as of each period end; each shown at its peak",
            "timeline": timeline}
    return {"signals": out, "meta": meta, "series": latest["series"]}


def save_signals(db: Database, result: dict) -> None:
    db.execute("DELETE FROM signals")
    db.executemany("INSERT OR REPLACE INTO signals VALUES(?,?,?)",
                   [(s["signal_id"], s["detection_date"], dumps(s)) for s in result["signals"]])
    db.set_meta("signal_meta", result["meta"])
    db.set_meta("signal_series", result["series"])


def load_signals(db: Database) -> dict:
    return {"signals": [loads(r["payload"]) for r in db.query("SELECT payload FROM signals")],
            "meta": db.get_meta("signal_meta", {}), "series": db.get_meta("signal_series", {})}
