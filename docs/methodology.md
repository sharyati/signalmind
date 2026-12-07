# Methodology

## 1. Ingestion and chunking
* Every file is hashed (SHA-256); an identical file is never processed twice. The original is copied to `data/uploads/`.
* Text is NFKC-normalised, hyphenated line breaks repaired, boilerplate lines dropped; numbers, dates and capitalisation are preserved.
* **Chunking** is sentence-aware: sentences are accumulated up to `chunk_size_tokens` (default 500) and whole trailing sentences are carried as overlap (default 75). "Tokens" are whitespace words - a documented approximation (≈ 1.3 sub-word tokens per word). Chunks never cross page boundaries so page numbers stay exact. A single sentence longer than the limit is split by words.

## 2. Entities
1. **Gazetteer** of domain entities (real companies for uploaded documents; fictional ones for the synthetic corpus), whole-word matching, longest match wins.
2. **Patterns** for money and quantities; corporate-suffix rule for unseen company names (confidence 0.5).
3. **spaCy NER** (if `en_core_web_sm` is installed) fills the gaps (confidence 0.7).
Every mention stores the method and a confidence. **Resolution is deliberately conservative:** alias → canonical via the gazetteer, identical normalised names, or an exact initialism of ≥ 3 letters. No fuzzy matching, so look-alike names stay separate.

## 3. Events and relations (rule based)
* Nine event types detected by trigger patterns, one per type per sentence; nested spans lose to higher-priority triggers ("shipping delays" is not also a "delay").
* **Dates:** `event_date` is only a date written in the same sentence and not after the publication date; otherwise it is `None`. The publication date is stored separately. Forward-looking dates ("by Q4 2026") never become event dates.
* **Polarity:** `abating` when easing/resolution language appears and is not negated ("does not improve" ≠ abating).
* **Confidence** is an additive heuristic (0.5 base, + entities, + date, + specific trigger, − hedging). It is not a calibrated probability.
* **Relations** need an explicit lexical pattern between the two mentions ("X manufactures Y", "X relies on Y", "hit by", "due to"). Co-occurrence alone only yields the weak `CONNECTED_TO` edge. `CAUSED_BY` requires a causal cue between two event triggers in the same sentence.

## 4. Retrieval
* **Vector:** cosine similarity on L2-normalised embeddings (Chroma/NumPy).
* **BM25:** Okapi, k1 = 1.5, b = 0.75, light suffix stemming, stop-word removal, and a small documented synonym expansion (expanded terms weigh 0.4).
* **Hybrid:** weighted Reciprocal Rank Fusion, `score = Σ w_r / (60 + rank_r)`. RRF avoids normalising scores that live on different scales.
* **Graph-enhanced:** seeds = entities and event types found in the question → nodes within `graph_depth` hops (documents/topics are not traversed) → each traversed edge contributes its own evidence chunk, weighted by edge type (AFFECTS/CAUSED_BY 1.0 … CONNECTED_TO 0.25), confidence and distance → this third ranking is fused with vector and BM25 by RRF. Chunks with ≥ 65% 4-shingle overlap are collapsed (syndicated copies).
* **Insufficient evidence:** an answer is refused when a capitalised name/number from the question never occurs in the corpus, or when < 34% of the question's content terms appear in the retrieved passages.

## 5. Time series and signals
* Series count **distinct, de-duplicated documents** per period (weekly if the corpus spans ≤ 240 days, else monthly). Near-duplicates (TF-IDF cosine ≥ 0.85) collapse to the earliest document. Distinct sources in the recent window are tracked to detect source concentration.
* **Publication-date** series measure reporting intensity; **event-date** series (only events that state a date) measure when things happened. They are separate series and never merged.
* Recent window = last `w` periods (default 4); baseline = all earlier periods. `z = (mean_recent − mean_baseline) / max(std_baseline/√w, 0.25)`; the floor stops a zero baseline from giving infinite scores. Slope = OLS slope; `pct_change` is undefined for a zero baseline. Fewer than 6 periods → **"Insufficient historical data"**.
* **Isolation Forest** compares series with each other on aggregate features (recent/baseline mean & std, normalised slope, z, acceleration, recent sources); it only runs with ≥ 8 series.
* **Classification:** observed trend (positive slope or new relationship) → statistical anomaly (z ≥ 2 or IF outlier, increasing) → **emerging signal** (anomaly + ≥ 3 distinct documents + ≥ 2 independent sources in the recent window).
* **Back-test:** `scan_history` recomputes signals "as of" every period end using only data published by then, then merges by signal id (peak version, first/last detection, active now). That is how the UI shows *when* a signal would first have fired.

## 6. Hypotheses
Event-type signals are clustered by shared entities (≥ 2). For each cluster: de-duplicated supporting events involving core entities, contradictions (same event type + shared entity + opposite polarity), graph paths, explicit AFFECTS targets, and an **evidence-strength score** (see `intelligence/evidence_assessment.py`: sources 0.30, diversity 0.15, relevance 0.20, dating 0.15, extraction quality 0.20, contradiction penalty −0.25). It is a triage label, **not a probability and not calibrated**. Title/description come from the LLM when ready (JSON-validated) or from a labelled template.

## 7. Known limitations
Rule-based extraction misses paraphrases and can mis-read negation/hedging; the demo corpus is tiny and synthetic; the benchmark was authored with the corpus; document frequency measures reporting, not reality; relationship counts in the demo graph are sparse (e.g. one SUPPLIES, three CAUSED_BY edges) because the patterns are strict by design.
