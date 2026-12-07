# Model documentation

| Component | Model / algorithm | Purpose | Notes |
|---|---|---|---|
| Embeddings (preferred) | `sentence-transformers/all-MiniLM-L6-v2` (384-d, ≈ 90 MB) | semantic chunk/query vectors | runs on CPU or Apple MPS; first use downloads the model once |
| Embeddings (fallback) | TF-IDF (1-2 grams) + TruncatedSVD ("LSA") | offline semantic-ish vectors | refit when the corpus changes; weaker than neural embeddings; labelled "fallback" |
| NER | gazetteer + regex + optional spaCy `en_core_web_sm` | entities | per-mention method + confidence |
| Topics | TF-IDF + KMeans (k by silhouette, 2..8) | document clusters | BERTopic is an optional extra (`nlp/topic_modeling.bertopic_topics`), not required |
| Anomaly | z-test on window mean; Isolation Forest (200 trees, contamination 0.1, seed 42) | unusual increases | IF compares series with each other; needs ≥ 8 series |
| Trend | OLS slope, rolling mean/std | direction & smoothing | |
| Local LLM | any installed Ollama model (suggested tiers in `llm/model_manager.py`) | answer wording, hypothesis wording | optional; outputs validated; never required |
| Retrieval fusion | RRF (k = 60) | combine rankers | |

**Intended use:** exploratory research triage over a small document set. **Not intended for:** forecasting, trading or safety decisions, or as evidence without reading the cited passages.

**Evaluation:** see `docs/rag_evaluation.md`. No forecasting accuracy is claimed - the project has no ground truth about future events, and none is invented.

**Reproducibility:** fixed seeds (`random_seed`), deterministic rules, hash-based IDs; LLM output is the only non-deterministic part and is labelled when used.

**Known failure modes:** negation and hedging in unusual wording; events described without trigger words; entities absent from the gazetteer when spaCy is off; syndicated copies edited beyond the 0.85 similarity threshold counting as independent; weekly series with very few documents giving large z-scores (mitigated by the 0.25 SE floor and the document/source minimums).
