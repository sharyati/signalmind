"""Plain-language explanation of every signal, built only from its measured numbers (no speculation)."""
from __future__ import annotations

LEVEL_NOTE = {
    "emerging_signal": "Emerging signal: a statistical anomaly that is also supported by several documents from independent sources.",
    "statistical_anomaly": "Statistical anomaly only: unusual versus its own history, but not enough independent documents/sources to call it an emerging signal.",
    "observed_trend": "Observed trend: a consistent upward slope or newly seen relationship; not statistically anomalous.",
}


def explain(sig: dict) -> str:
    unit = sig.get("period_unit", "period")
    pct = sig.get("pct_change")
    parts = [LEVEL_NOTE.get(sig["classification"], "")]
    if sig["signal_type"] in ("new_relationship", "community_change"):
        parts.append(f"Detected {sig['detection_date']}. {sig.get('detail', '')}".strip())
    else:
        prev, cur = sig["previous_frequency"], sig["current_frequency"]
        parts.append(f"Documents per {unit} (de-duplicated, {sig['date_basis']} dates) rose from {prev:.2f} (baseline) to {cur:.2f} (last "
                     f"{sig.get('window_periods', '?')} {unit}s)" + (f", a {pct:+.0%} change" if pct is not None else ", from a zero baseline") + ".")
        if sig.get("zscore") is not None:
            parts.append(f"Z-score {sig['zscore']:.1f}" + (f"; Isolation-Forest anomaly score {sig['anomaly_score']:.2f}" if sig.get("anomaly_score") is not None else "") + ".")
        parts.append(f"Recent window: {sig['n_docs_recent']} independent document(s) from {sig['n_sources_recent']} source(s).")
    parts.append("This describes reporting patterns in the corpus. It is not proof that a real-world event will occur.")
    return " ".join(p for p in parts if p)
