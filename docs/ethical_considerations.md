# Ethical considerations

* **Synthetic data is labelled.** The demo corpus uses fictional companies for all invented events, flags every file `synthetic: true`, prefixes the source name with "SYNTHETIC ·" and uses `synthetic://` URLs. Real place names appear only as geography. Do not present demo output as real news.
* **No overclaiming.** Observed trend, statistical anomaly, emerging signal, hypothesis and verified outcome are separate concepts. Evidence strength is not a probability. Anomalies describe reporting patterns, not future events.
* **No invented causation.** Causal edges require an explicit cue in the source text; verification flags causal wording in answers that no cited sentence supports.
* **Provenance and verifiability.** Every claim is traceable to a stored chunk; citations are validated against the database; unknown markers are stripped.
* **Honest AI disclosure.** When no LLM is used the answer says so; the "multi-agent" system is documented as orchestrated software roles.
* **Source rights.** The application only reads files you provide. It does not scrape, bypass paywalls or redistribute documents; uploaded private files stay in `data/uploads/` which is git-ignored. Respect licences of anything you ingest.
* **Bias and error.** Rule-based extraction favours entities in the gazetteer and English phrasing; reported frequency favours widely covered companies. Always read the cited passage before relying on a result.
* **Dual use / harm.** An early-warning tool can be misused to move markets or pressure suppliers. Treat outputs as research leads, disclose their limits, and do not act on them without independent confirmation.
* **Privacy.** Everything stays on your machine; no telemetry. Documents may contain personal data - redact before sharing exports.
