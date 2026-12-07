# RAG evaluation

**Benchmark:** 40 questions (8 factual, 8 multi-document, 6 entity-relationship, 5 temporal, 5 cross-document, 4 contradiction, 4 unanswerable) in `evaluation/benchmark_dataset.py`. Ground truth is explicit: expected documents are chosen by tag selectors over the generator's `ground_truth.json`; expected evidence is literal phrases. Syndicated copies are never "expected" - retrieving a copy counts as retrieving its original.

**Retrieval metrics (document level, ranked unique documents):** Precision@K, Recall@K (K = 5, 10), MRR, document coverage (expected docs present among the top-K *chunks*), evidence coverage (expected phrases present in the top-K chunk text).

**Answer metrics (deterministic, no LLM judge):** citation coverage (answer sentences with a valid marker), citation validity (marker → stored chunk containing the excerpt), citation correctness (cited document is expected), completeness (expected phrases in the answer), faithfulness *proxy* (≥ 50% of a sentence's content words occur in its cited excerpt), unsupported-claim rate (1 − faithfulness), correct refusal on unanswerable questions, false refusal on answerable ones.

**Operational:** retrieval latency, graph-traversal latency, answer latency, Python peak memory (`tracemalloc`) per mode. LLM latency is recorded only when `--use-llm` and a model is ready.

**Human review:** the Model Evaluation page stores 1-5 ratings per (question, mode) in `human_reviews`.

**Run:** `python scripts/run_evaluation.py` (or the button on page 8) → `reports/rag_comparison.md`, `data/exports/evaluation_results.json`, `evaluation_per_question.csv`.

**Reading results honestly:** the report lists every question where graph-enhanced retrieval did *not* beat hybrid. Graph evidence tends to help cross-document questions and hurt precise entity/temporal lookups because graph-ranked chunks add breadth; with 40 questions on a 55-document synthetic corpus, differences of a few hundredths are noise. Faithfulness here is lexical - extractive answers score high by construction; the metric becomes informative with an LLM (`--use-llm`).
