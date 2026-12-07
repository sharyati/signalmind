# SignalMind

**AI-Powered Intelligence Discovery and Early Warning System** - a local-first research platform that discovers hidden patterns across documents, connects events through a temporal knowledge graph, flags unusual changes, and produces **evidence-backed hypotheses** (never verified facts or predictions).

> Everything runs on your Mac (Apple Silicon friendly), costs ₹0, needs no API key, no cloud and no credit card. The demo corpus is **synthetic** (fictional companies, clearly labelled).

## 1-3. Overview, problem, business use case
Supply-chain analysts read dozens of reports: a foundry outage in one, longer lead times in another, shipping congestion in a third. SignalMind connects them: it extracts entities/events with provenance, builds a graph, answers questions with citations, detects unusual increases in *reporting*, and assembles hypotheses with supporting **and contradicting** evidence, an uncertainty explanation and recommended follow-up. Initial domain: semiconductor & electronics supply chains.

## 4. Architecture
See [docs/architecture.md](docs/architecture.md) (Mermaid diagram). Layers: ingestion → NLP → storage (SQLite + vectors + graph) → hybrid RAG → predictive intelligence → multi-agent workflow → Streamlit UI.

## 5. Technology stack
Python · Streamlit · Plotly · SQLite · ChromaDB (NumPy fallback) · Sentence-Transformers `all-MiniLM-L6-v2` (LSA fallback) · spaCy (optional) · scikit-learn · NetworkX · Ollama (optional) · PyMuPDF · BeautifulSoup · pytest.

## 6-9. NLP, knowledge graph, vector, BM25 retrieval
Sentence-aware chunks (≈500/75 words) → gazetteer + patterns (+ spaCy) → conservative entity resolution → rule-based events (9 types, polarity, publication-vs-event dates) and relations; typed provenance-carrying graph (12 node types, 14 edge types); vector search; Okapi BM25 with documented synonym expansion. Details: [docs/methodology.md](docs/methodology.md), [docs/knowledge_graph_design.md](docs/knowledge_graph_design.md).

## 10. Graph-enhanced RAG
Three comparable modes - **Vector**, **Hybrid (vector + BM25, RRF)**, **Graph-enhanced (adds graph evidence as a third ranker)** - selectable in the UI, with a "compare all" view. Answers show citations (validated against stored chunks), entities, graph relationships, contradicting evidence, limitations and uncertainty. Out-of-corpus questions are refused.

## 11. Local LLM
Optional Ollama integration with status checks, installed-model picker and hardware-aware suggestions; **never downloads anything automatically**. Without it: extractive answers and template hypotheses, always labelled "no LLM used". See [docs/setup_macos.md](docs/setup_macos.md).

## 12. Multi-agent architecture
Research → Knowledge Graph → Trend → Analyst → Verification → Reporting; structured results, audit log, cache, ≤ 2 attempts per agent, ≤ 1 LLM call per run. These are orchestrated software roles, **not six AI models**.

## 13-14. Emerging signals and hypotheses
De-duplicated weekly/monthly document counts → z-score, Isolation Forest, slope → *observed trend / statistical anomaly / emerging signal*, with a historical back-test ("when would this have fired?"). Hypotheses carry an **evidence-strength score (0-100, not a probability)** with a visible breakdown; investigators can accept, reject, mark inconclusive and add notes.

## 15. Evaluation
40-question benchmark (factual, multi-document, entity-relationship, temporal, cross-document, contradiction, unanswerable) with deterministic metrics (P@K, R@K, MRR, document/evidence coverage, citation coverage/correctness, lexical faithfulness, refusals, latency, memory) and a human-review form. [docs/rag_evaluation.md](docs/rag_evaluation.md)

## 16. Results (from the run that produced `reports/`; re-run on your machine)
Run conditions: synthetic corpus (55 docs), **LSA fallback embeddings, NumPy vector store, extractive answers, no spaCy** - i.e. the weakest configuration, executed in a Linux sandbox. Your numbers with MiniLM/Chroma/spaCy will differ.

| Mode | P@5 | R@5 | MRR | Cite. correctness | Retrieval ms |
|---|---|---|---|---|---|
| Vector | 0.333 | 0.742 | 0.830 | 0.381 | 6.6 |
| Hybrid | 0.367 | 0.783 | 0.828 | 0.448 | 8.0 |
| Graph-enhanced | 0.361 | 0.753 | 0.841 | 0.388 | 22.4 |

Graph-enhanced beat hybrid on 11 questions, tied on 16 and was worse on 9 (e.g. precise entity and temporal lookups) - it helped most on cross-document questions (Recall@5 0.63 vs 0.40). With 40 questions and a synthetic corpus, treat small differences as noise. Pipeline output: 55 documents → 320 mentions, 56 entities, 130 events, 249 graph nodes / 884 edges, 19 emerging signals (e.g. *shortage*, first flagged 2026-03-01, a month before it peaked), 4 hypotheses. Full tables: [reports/](reports/).

## 17-18. Installation and execution
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && python -m spacy download en_core_web_sm   # spaCy optional
python scripts/inspect_environment.py      # what can this Mac run?
python scripts/run_pipeline.py             # build everything from the demo corpus
streamlit run app.py                       # http://localhost:8501
python scripts/run_evaluation.py           # benchmark → reports/rag_comparison.md
python -m pytest -q                        # tests
```
Pipeline flags: `--input-dir --output-dir --model --force --dataset-size --seed --embedding-backend --vector-backend`. Full guide: [docs/setup_macos.md](docs/setup_macos.md).

## 19. Screenshots
**None are included on purpose.** The UI could not be run where this repository was generated, and screenshots must not be invented. After `streamlit run app.py`, capture your own into `docs/screenshots/` and link them here.

## 20. Limitations
Rule-based extraction (misses paraphrase; sparse relationship edges), synthetic benchmark authored with the corpus, lexical faithfulness proxy, reporting frequency ≠ reality, English only, no OCR for scanned PDFs, one-time model downloads required for neural embeddings/spaCy/LLM. **The Streamlit UI, ChromaDB, sentence-transformers, spaCy, PyMuPDF and Ollama paths were not executed in the generation environment** (no network); they are covered by fallbacks and by tests that skip when the library is absent - run `pytest -q` and the app on your Mac to verify them.

## 21. Ethical considerations
Synthetic data is labelled; no scraping; no causal claims without an explicit cue; no probability claims; outputs are research leads. [docs/ethical_considerations.md](docs/ethical_considerations.md)

## 22. Future improvements
Neural NER + hand-labelled extraction benchmark; calibrate the evidence score against analyst judgement; incremental graph updates; real, licensed corpora; LLM-assisted faithfulness checks with human audit; OCR; multilingual support.

## Project layout
`app.py`, `pages/` (9 pages), `ingestion/`, `nlp/`, `retrieval/`, `knowledge_graph/`, `llm/`, `prediction/`, `intelligence/`, `agents/`, `evaluation/`, `visualization/`, `database/`, `scripts/`, `tests/`, `docs/`, `reports/`, `data/` (git-ignored except `sample_corpus/`).

## Publishing to GitHub
```bash
git init && git add . && git commit -m "SignalMind: local AI intelligence platform"
git branch -M main
git remote add origin https://github.com/<you>/signalmind-ai-intelligence-platform.git && git push -u origin main
```
`.gitignore` excludes virtual environments, secrets, databases, vectors, uploads and model files.
