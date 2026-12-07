import numpy as np
import pandas as pd

from intelligence.contradiction_analysis import counter_evidence, find_contradictions
from intelligence.evidence_assessment import assess
from intelligence.hypothesis_engine import generate_hypotheses
from llm.structured_output import extract_json, validate_keys
from prediction.anomaly_detection import isolation_scores
from prediction.emerging_signals import load_signals, scan_history
from prediction.trend_analysis import analyze_series
from tests.helpers import FakeModels, get_env


def test_trend_statistics_on_known_series():
    s = pd.Series([1, 1, 2, 1, 1, 2, 1, 1, 6, 7, 6, 7], dtype=float)
    r = analyze_series(s, "k", window=4, min_periods=6)
    assert r.status == "ok" and r.recent_mean == 6.5 and r.baseline_mean == 1.25 and r.zscore > 4 and r.slope > 0
    assert abs(r.pct_change - (6.5 - 1.25) / 1.25) < 1e-9 and len(r.rolling_mean) == 12


def test_insufficient_history_is_reported_not_guessed():
    r = analyze_series(pd.Series([1, 2, 3]), "k", 4, 6)
    assert r.status == "insufficient_historical_data" and r.zscore == 0.0


def test_flat_series_is_not_anomalous_and_zero_baseline_flagged_new():
    flat = analyze_series(pd.Series([2.0] * 12), "f", 4, 6)
    assert flat.zscore == 0 and not flat.new_topic
    new = analyze_series(pd.Series([0] * 8 + [1, 2, 1, 2], dtype=float), "n", 4, 6)
    assert new.new_topic and new.pct_change is None and new.zscore > 2


def test_isolation_forest_needs_enough_series_and_finds_outlier():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(0, 1, (30, 7)), columns=["recent_mean", "baseline_mean", "baseline_std", "slope_norm", "zscore", "acceleration", "recent_sources"])
    X.iloc[0] = 12
    s = isolation_scores(X, 0.05, 1)
    assert s.anomaly_score.idxmax() == X.index[0] and bool(s.loc[X.index[0], "is_outlier"])
    assert isolation_scores(X.head(4)).empty


def test_scan_finds_shortage_signal_before_peak_and_collapses_duplicates():
    svc = get_env()
    sig = load_signals(svc.db)
    assert sig["meta"]["status"] == "ok" and sig["meta"]["duplicates_collapsed"] == 3
    short = next(s for s in sig["signals"] if s["signal_type"] == "event_frequency" and s["subject"] == "shortage")
    assert short["classification"] == "emerging_signal" and short["first_detected"] <= "2026-03-15"
    assert short["n_sources_recent"] >= 2 and short["n_docs_recent"] >= 3 and "not proof" in short["explanation"]


def test_duplicates_do_not_create_a_signal_by_themselves():
    from tests.helpers import fresh_env
    base = "Several automakers cut production because of a shortage of microcontrollers at NovaFab Foundry."
    files = {f"d{i}.txt": f"---\nsource: S{i}\ndate: 2026-03-0{i + 1}\n---\n{base} (copy {i})" for i in range(5)}
    files.update({f"bg{j}.txt": f"---\nsource: B\ndate: 2026-0{1 + j // 8}-{1 + (j % 8) * 3:02d}\n---\nHelix Microsystems posted a steady quarter number {j} with stable demand." for j in range(16)})
    svc, _ = fresh_env(files)
    sig = load_signals(svc.db)
    assert sig["meta"].get("duplicates_collapsed", 0) >= 3
    assert not [s for s in sig["signals"] if s["subject"] == "shortage" and s["classification"] == "emerging_signal"]


def test_contradictions_are_detected_between_sources():
    svc = get_env()
    pairs = find_contradictions(svc.db, ["shortage"], ["component:microcontroller"])
    assert pairs and all(p["claim"]["polarity"] == "active" and p["counter"]["polarity"] == "abating" for p in pairs if p["claim"])
    assert counter_evidence(svc.db, ["shipping_disruption"])


def test_evidence_assessment_is_bounded_and_penalises_contradictions():
    ev = [{"document_id": f"D{i}", "source_name": f"S{i % 4}", "source_type": ["news", "wire", "analyst", "x"][i % 4], "date": "2026-03-01", "confidence": 0.8, "n_core_entities": 2} for i in range(6)]
    a = assess(ev, [])
    b = assess(ev, [{"counter": {"document_id": "Z1"}}, {"counter": {"document_id": "Z2"}}, {"counter": {"document_id": "Z3"}}])
    assert 0 <= b["score"] < a["score"] <= 100 and assess([], [])["score"] == 0
    assert assess(ev[:1], [])["factors"]["independent_sources"] == 0


def test_hypotheses_have_required_fields_and_are_not_presented_as_facts():
    svc = get_env()
    hyps = svc.hypotheses.list()
    assert hyps
    required = {"hypothesis_id", "title", "description", "related_entities", "related_events", "supporting_evidence", "contradictory_evidence", "source_document_ids",
                "relevant_dates", "graph_paths", "detection_methodology", "evidence_strength", "uncertainty", "potential_consequences", "recommended_research_actions"}
    for h in hyps:
        assert required <= set(h) and 0 <= h["evidence_strength"] <= 100 and "not a verified fact" in h["status_note"]
        assert h["generation_method"].startswith("Template") and "probab" not in h["description"].lower()
        assert all(e["source_name"] and e["chunk_id"] for e in h["supporting_evidence"])


def test_hypothesis_llm_output_validated_and_invalid_json_falls_back():
    svc = get_env()
    sig = load_signals(svc.db)
    good = generate_hypotheses(svc.db, svc.graph(), sig, svc.settings, FakeModels('{"title": "T", "description": "D"}'), 1)
    bad = generate_hypotheses(svc.db, svc.graph(), sig, svc.settings, FakeModels("not json at all"), 1)
    assert good[0]["generation_method"] == "ollama:fake" and bad[0]["generation_method"].startswith("Template")
    assert extract_json("```json\n{\"a\": 1}\n```") == {"a": 1} and not validate_keys({"title": ""}, {"title": str})


def test_review_status_persists_across_regeneration():
    svc = get_env()
    h = svc.hypotheses.list()[0]
    svc.hypotheses.set_status(h["hypothesis_id"], "accepted", "my note")
    svc.hypotheses.save(h)
    again = svc.hypotheses.get(h["hypothesis_id"])
    assert again["status"] == "accepted" and again["notes"] == "my note"
