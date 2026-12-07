# SignalMind - interview preparation

> Be ready to say what is real and what is not: the corpus is synthetic, extraction is rule-based, signals are statistical flags, and no forecasting accuracy is claimed. Re-run `scripts/run_evaluation.py` on your own machine and quote *your* numbers.

## A. Project introduction
**60 seconds.** SignalMind is a local-first research-intelligence tool. It ingests documents, extracts companies, components and events with provenance, builds a temporal knowledge graph, answers questions with cited evidence (vector, hybrid or graph-enhanced RAG), watches for unusual increases in reporting, and turns those into evidence-scored hypotheses with the contradicting evidence next to them. It runs on a MacBook Air with no paid API, and it degrades gracefully when no LLM is installed.

**2 minutes.** Add: the demo domain is semiconductor supply chains with a synthetic corpus of 55 documents in five storylines (a shortage after a fab outage, a logistics disruption, export controls, new capacity, background noise) plus syndicated duplicates and counter-evidence. Pipeline: clean → sentence-aware chunks → gazetteer/pattern NER → rule-based events and relations → embeddings + BM25 + graph. Trend detection uses de-duplicated document counts per week, z-scores and an Isolation Forest, and I back-test it by recomputing signals "as of" each week. Hypotheses are clustered signals with an evidence-strength score that I explicitly do not call a probability. A six-role orchestrated workflow produces a verified report.

**5 minutes (technical).** Walk the architecture diagram: ingestion (SHA-256 registry) → NLP (chunking, entity resolution, events with publication-vs-event-date separation, polarity) → SQLite + vector store + NetworkX graph with provenance on every edge → three retrieval modes fused by Reciprocal Rank Fusion → time series with duplicate collapse and source-diversity checks → classification observed trend / anomaly / emerging signal → hypothesis engine (clusters, contradictions, graph paths, weighted evidence score) → agents (Research, Graph, Trend, Analyst, Verification, Reporting) with audit log, bounded retries and cache → evaluation harness with 40 questions, deterministic metrics and a per-question "where graph RAG lost" table. Finish with limitations and what you would do next (spaCy + neural embeddings, real corpora, human-labelled benchmark, LLM-judged faithfulness with human spot-checks).

## B. NLP
1. **What is NLP?** Computational methods for processing human language - here cleaning, segmentation, entity/event extraction, embeddings, topic discovery.
2. **What is named entity recognition?** Finding spans that name real-world things and typing them (Company, Location…). I combine a gazetteer (high precision), patterns, and optional spaCy (higher recall, lower precision); each mention records its method and confidence.
3. **What is entity resolution?** Deciding that different strings denote one entity (TSMC = Taiwan Semiconductor Manufacturing Company). Mine is deliberately conservative - alias tables, identical normalised names, exact initialisms - because a wrong merge silently corrupts the graph, while a missed merge is visible and fixable.
4. **What is event extraction?** Turning sentences into structured events (type, entities, date, evidence). Mine uses trigger patterns per type, one event per type per sentence, and separates the *event date* (only if the sentence states one) from the *publication date*.
5. **What are sentence embeddings?** Dense vectors where semantically similar sentences are close. MiniLM-L6 gives 384-d vectors; I L2-normalise so cosine = dot product. The offline fallback is LSA (TF-IDF + SVD).
6. **What is semantic similarity?** A distance between embeddings (cosine). It captures paraphrase but can miss exact identifiers - which is why I add BM25.
7. **What is topic modelling?** Discovering themes without labels. I use TF-IDF + KMeans (k by silhouette) with top-term labels; BERTopic is an optional extra. Clusters are unstable across data changes, so event types and entities are the primary trend subjects.

## C. RAG
8. **What is RAG?** Retrieve evidence passages, then generate an answer constrained to them, so claims can be cited and checked.
9. **Why chunk?** Embedding/LLM context limits and precision: a 500-word chunk matches a question better than a whole document and gives a precise citation. I split on sentences with overlap so facts are not cut in half.
10. **What are embeddings and how does vector search work?** Text → vector; the query is embedded and the nearest chunk vectors by cosine are returned (exact search here; HNSW inside Chroma).
11. **What is BM25?** A probabilistic keyword ranker: term frequency with saturation (k1) and length normalisation (b), weighted by inverse document frequency. Strong on rare exact terms and numbers.
12. **What is hybrid retrieval and why RRF?** Combining rankers. Cosine scores and BM25 scores have different scales, so I fuse by rank: Σ w/(60+rank). It is robust and needs no tuning.
13. **What is GraphRAG (as I built it)?** Question → seed entities/event types → graph neighbourhood → each traversed edge contributes its evidence chunk (weighted by edge type, confidence, distance) → fused with vector/BM25. Edge types matter: AFFECTS counts more than a co-occurrence edge, and no path is treated as causal.
14. **What are precision and Recall@K?** Precision@K = relevant documents among the top K ÷ K; Recall@K = relevant retrieved ÷ all relevant.
15. **What is hallucination and how do I limit it?** The model asserting unsupported content. Controls: grounded prompts, numbered evidence, citation validation against the database, stripping unknown markers, refusal when key terms are absent, a verification agent, and an extractive fallback.
16. **How do citations improve reliability?** They make every claim checkable. Mine are rebuilt from stored chunks and must contain the excerpt literally; a fabricated citation fails validation.
17. **Did graph RAG win?** Not uniformly. On my benchmark it helped cross-document questions and was worse on precise entity/temporal lookups, and it costs more latency. That is why the evaluation page lists every question where it lost. (Quote your own run.)

## D. Knowledge graphs
18. **Nodes, edges, typed relationships?** Nodes are entities/events/documents; edges are labelled relations. Typing lets me validate (a Company can MANUFACTURE a Component, not a Location) and weigh evidence.
19. **What is graph traversal?** Following edges outward from seeds (BFS/Dijkstra up to a depth). I never traverse document or topic nodes for evidence ranking.
20. **What is a temporal knowledge graph?** Edges carry time. Mine stores an event timestamp (or publication date, with the basis recorded) so I can build date-filtered views and monthly snapshots.
21. **How do you preserve provenance?** Every edge stores source document, chunk, evidence sentence, timestamp, confidence and extraction method; tests assert this for every edge.
22. **Why NetworkX?** No infrastructure, fast enough for thousands of nodes, many algorithms, JSON serialisation. A graph DB makes sense at millions of edges or multi-user writes.
23. **Co-occurrence vs relationship vs causation?** Co-occurrence → weak CONNECTED_TO. A verb pattern ("X relies on Y") → a reported relationship. A causal cue between two events in the same sentence → CAUSED_BY, which records that the *text* claims causation; I do not verify it.

## E. Machine learning and statistics
24. **What is Isolation Forest?** An ensemble of random trees; points that need fewer splits to isolate are anomalous. I apply it across series using aggregate features, not within one series.
25. **What is anomaly detection?** Finding observations unusual relative to a baseline. A flag is a question, not an answer.
26. **What is clustering?** Grouping similar items without labels (KMeans on TF-IDF/SVD).
27. **What is a time-series trend / rolling average?** The slow-moving direction of a series; the rolling mean smooths noise over a window, the rolling std shows local variability.
28. **What is a z-score and how did I use it?** (x − μ)/σ. I test the recent-window mean against the baseline with σ/√w and a 0.25 floor so a zero baseline cannot produce infinity.
29. **What is concept drift?** The data-generating process changing over time. In text: new vocabulary or reporting habits; it makes old baselines stale, so baselines are windowed and the back-test is re-run.
30. **How do you evaluate emerging-signal detection?** Back-test by recomputing signals as of each week; check lead time versus the underlying storyline, false positives on stable series, and robustness to duplicates. With real data you would need labelled outcomes; I do not claim forecasting accuracy.
31. **Why de-duplicate before counting?** Four syndicated copies of one story would look like a four-fold surge. I collapse near-duplicates (cosine ≥ 0.85) and require ≥ 2 independent sources.

## F. Agents
32. **What is an AI agent?** A component that observes state, decides/acts, and returns results toward a goal. Mine are deterministic software roles with optional LLM use.
33. **How is an agent different from a function?** Mainly autonomy and tool/LLM use; mine have little autonomy by design: fixed order, structured I/O, logged, bounded retries.
34. **What is orchestration and how do agents exchange data?** A controller sequences them and passes a shared state; each returns a validated `AgentResult` (status, output, evidence refs, duration).
35. **Why a verification agent?** To check the final answer against evidence: citation validity, uncited sentences, weak lexical support, causal wording without an explicit cause, and contradicting documents.
36. **How do you prevent infinite loops?** No cycles in the graph of agents, max two attempts per agent, cached results, at most one LLM call per run.
37. **Are these six AI models?** No - six software roles; at most one local LLM call. Claiming otherwise would be dishonest.

## G. System design
38. **How does ingestion work?** Hash → registry → loader by type → processed JSON → NLP. Duplicate files are rejected; failures are recorded per document and never stop the batch.
39. **How are documents stored?** Originals in `uploads/`, extracted text in `processed/`, metadata/chunks/entities/events/relations in SQLite, vectors in Chroma/NumPy, the graph as JSON.
40. **How does the system work offline?** After one-time downloads everything is local; fallbacks (LSA, NumPy store, extractive answers) work with no network.
41. **How do you control model memory?** Hardware-aware tiers, small models, one model at a time, `num_ctx` limits, no automatic downloads, an LLM-free mode.
42. **How do you handle publication date vs event date?** Separate fields and separate series; an event date must be written in the sentence and not exceed the publication date; unknown stays `None`.
43. **How would you scale it?** Batch embeddings with the cache, a real vector index (already Chroma), incremental graph updates instead of full rebuilds, a graph DB at scale, a labelled benchmark from real documents, and a queue for ingestion.
44. **What would you do differently with real data?** Evaluate extraction against hand-labelled sentences, add neural NER, calibrate the evidence score against analyst judgements, and track source independence properly (syndication networks).
45. **What are the main weaknesses?** Rule-based extraction recall, synthetic evaluation, lexical faithfulness proxy, sparse relationship edges, and reporting frequency ≠ reality.
46. **Business use case?** Procurement and supply-chain analysts get an auditable early-warning feed: *what changed, according to whom, with what contradicting evidence*, instead of a black-box score.
