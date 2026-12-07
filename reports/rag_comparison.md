# RAG comparison report

_Generated 2026-12-06 14:45. 40 benchmark questions on the synthetic corpus._

- Embedding backend: **lsa-tfidf-svd (fallback)** · vector store: **numpy-fallback** · answers: **extractive fallback (no LLM)**
- Peak Python memory per mode (tracemalloc, MB): {'vector': 0.95, 'hybrid': 1.1, 'graph': 2.69}

## Aggregate metrics (mean over questions)

| mode   |   P@5 |   R@5 |   P@10 |   R@10 |   MRR |   DocCov@5 |   EvCov@5 |   CiteCov |   CiteCorrect |   Complete |   Faithful* |   Unsupp |   Refusal✓ |   Retr ms |   Graph ms |
|:-------|------:|------:|-------:|-------:|------:|-----------:|----------:|----------:|--------------:|-----------:|------------:|---------:|-----------:|----------:|-----------:|
| vector | 0.333 | 0.742 |  0.214 |  0.871 | 0.83  |      0.742 |     0.972 |     0.972 |         0.381 |      0.917 |       0.971 |    0.029 |          1 |     6.556 |      0     |
| hybrid | 0.367 | 0.783 |  0.222 |  0.898 | 0.828 |      0.783 |     0.972 |     0.972 |         0.448 |      0.917 |       1     |    0     |          1 |     7.981 |      0     |
| graph  | 0.361 | 0.753 |  0.228 |  0.882 | 0.841 |      0.753 |     0.972 |     0.972 |         0.388 |      0.944 |       1     |    0     |          1 |    22.444 |     13.269 |

\* Faithfulness is a lexical proxy (see docs/rag_evaluation.md). Unanswerable questions only contribute to the refusal metric; answerable ones to the rest.

## Graph-enhanced vs Hybrid, per question

Graph better: **11** · tie: **16** · graph worse: **9**

### Questions where graph-enhanced retrieval did NOT improve on hybrid

```
question_id                type  graph_mrr  hybrid_mrr  graph_recall@5  hybrid_recall@5 graph_vs_hybrid
        C02       contradiction      1.000       1.000           0.500              1.0           worse
        C03       contradiction      0.250       1.000           0.500              1.0           worse
        E01 entity-relationship      0.333       1.000           1.000              1.0           worse
        E04 entity-relationship      0.500       1.000           1.000              1.0           worse
        E06 entity-relationship      0.100       1.000           0.000              1.0           worse
        M05      multi-document      1.000       1.000           0.500              1.0           worse
        M06      multi-document      1.000       1.000           0.167              0.5           worse
        T01            temporal      1.000       1.000           0.500              1.0           worse
        T04            temporal      0.333       0.333           0.500              1.0           worse
```

### By question type (graph vs hybrid vs vector)

```
mode                 graph  hybrid  vector
type                                      
contradiction        0.600   0.600   0.600
cross-document       0.633   0.400   0.400
entity-relationship  0.750   0.889   0.889
factual              1.000   1.000   1.000
multi-document       0.631   0.683   0.589
temporal             0.800   1.000   0.850
unanswerable           NaN     NaN     NaN
```

## Caveats

- The corpus is small, synthetic and written by the same project that generated the questions; results show relative behaviour of the methods, not real-world accuracy.
- With the LSA fallback embedding the vector retriever is weaker than a neural model; re-run on your Mac with `sentence-transformers` installed and compare.
- Differences of a few hundredths on 40 questions are within noise; use the per-question CSV before drawing conclusions.
