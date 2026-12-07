"""Runs Vector RAG vs Hybrid RAG vs Graph-enhanced RAG over the benchmark and records retrieval, answer and operational metrics."""
from __future__ import annotations

import json
import time
import tracemalloc

import numpy as np
import pandas as pd

from evaluation.answer_evaluation import evaluate_answer
from evaluation.benchmark_dataset import build_benchmark, load_truth
from evaluation.retrieval_metrics import (document_coverage, evidence_coverage, precision_at_k, ranked_docs, recall_at_k, reciprocal_rank)
from retrieval.citation_manager import CitationManager
from retrieval.retrieval_pipeline import MODES


def key_maps(svc, truth) -> tuple[dict, dict, dict]:
    """title -> key, doc_id -> key, doc_id -> canonical doc_id (copies map to their original)."""
    title_to_key = {d["title"]: d["key"] for d in truth["docs"]}
    dup_of = {d["key"]: d["dup_of"] for d in truth["docs"]}
    id_to_key = {r["document_id"]: title_to_key.get(r["document_title"]) for r in svc.db.query("SELECT document_id, document_title FROM documents")}
    key_to_id = {k: i for i, k in id_to_key.items() if k}
    canon = {i: key_to_id[dup_of[k]] if dup_of.get(k) and dup_of[k] in key_to_id else i for i, k in id_to_key.items() if k}
    return id_to_key, key_to_id, canon


def run_comparison(svc, sample_dir=None, ks=(5, 10), use_llm: bool = False, progress=None) -> dict:
    sample_dir = sample_dir or svc.paths.sample_corpus
    truth = load_truth(sample_dir)
    bench = build_benchmark(truth)
    _, key_to_id, canon = key_maps(svc, truth)
    cm = CitationManager(svc.db)
    rows, kmax = [], max(ks)
    mem = {}
    for mi, mode in enumerate(MODES):
        tracemalloc.start()
        for qi, q in enumerate(bench):
            relevant = {key_to_id[k] for k in q["expected_doc_keys"] if k in key_to_id}
            t0 = time.perf_counter()
            res = svc.retrieval.retrieve(q["question"], mode, kmax)
            lat = time.perf_counter() - t0
            docs = ranked_docs(res.chunks, canon)
            row = {"question_id": q["id"], "type": q["type"], "mode": mode, "answerable": q["answerable"], "n_expected": len(relevant),
                   "retrieval_latency_ms": lat * 1000, "graph_latency_ms": res.timings.get("graph_s", 0.0) * 1000,
                   "top_docs": docs[:5]}
            for k in ks:
                row[f"precision@{k}"] = precision_at_k(docs, relevant, k) if q["answerable"] else float("nan")
                row[f"recall@{k}"] = recall_at_k(docs, relevant, k) if q["answerable"] else float("nan")
                row[f"doc_coverage@{k}"] = document_coverage(res.chunks, relevant, canon, k) if q["answerable"] else float("nan")
                row[f"evidence_coverage@{k}"] = evidence_coverage(res.chunks, q["evidence_phrases"], k) if q["answerable"] else float("nan")
            row["mrr"] = reciprocal_rank(docs, relevant) if q["answerable"] else float("nan")
            t1 = time.perf_counter()
            ans = svc.answers.generate(q["question"], res, use_llm=use_llm)
            row["answer_latency_ms"] = (time.perf_counter() - t1) * 1000
            row["generation_method"] = ans.generation_method
            row.update(evaluate_answer(ans.to_dict(), relevant, q["evidence_phrases"], q["answerable"], cm, canon))
            rows.append(row)
            if progress:
                progress((mi * len(bench) + qi + 1) / (len(MODES) * len(bench)), f"{mode}: {q['id']}")
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        mem[mode] = round(peak / 1e6, 2)
    df = pd.DataFrame(rows)
    num = [c for c in df.columns if df[c].dtype.kind == "f"]
    by_mode = df.groupby("mode")[num].mean(numeric_only=True).reindex(list(MODES))
    by_type = df.groupby(["type", "mode"])[["recall@5", "mrr", "evidence_coverage@5"]].mean().round(3)
    # where does graph-enhanced retrieval fail to beat hybrid?
    piv = df[df.answerable].pivot(index="question_id", columns="mode", values=["mrr", "recall@5", "evidence_coverage@5"])
    cmp_rows = []
    for qid in piv.index:
        g = tuple(np.nan_to_num(piv.loc[qid, (m, "graph")]) for m in ("mrr", "recall@5", "evidence_coverage@5"))
        h = tuple(np.nan_to_num(piv.loc[qid, (m, "hybrid")]) for m in ("mrr", "recall@5", "evidence_coverage@5"))
        verdict = "better" if sum(g) > sum(h) + 1e-9 else "worse" if sum(g) < sum(h) - 1e-9 else "tie"
        cmp_rows.append({"question_id": qid, "type": df[df.question_id == qid].type.iloc[0], "graph_mrr": g[0], "hybrid_mrr": h[0], "graph_recall@5": g[1],
                         "hybrid_recall@5": h[1], "graph_vs_hybrid": verdict})
    cmp = pd.DataFrame(cmp_rows)
    result = {"n_questions": len(bench), "ks": list(ks), "generation": "ollama LLM" if use_llm and svc.models.status()["ready"] else "extractive fallback (no LLM)",
              "embedding_backend": svc.backend.name, "vector_store": svc.store.kind, "by_mode": by_mode.round(4).reset_index().to_dict("records"),
              "by_type": by_type.reset_index().to_dict("records"), "graph_vs_hybrid": cmp.to_dict("records"), "peak_python_memory_mb": mem,
              "rows": df.drop(columns=["top_docs"]).to_dict("records"), "top_docs": {f"{r['question_id']}|{r['mode']}": r["top_docs"] for r in rows}}
    out = svc.paths.exports / "evaluation_results.json"
    out.write_text(json.dumps(result, default=lambda o: None if (isinstance(o, float) and np.isnan(o)) else str(o)))
    df.to_csv(svc.paths.exports / "evaluation_per_question.csv", index=False)
    return result
