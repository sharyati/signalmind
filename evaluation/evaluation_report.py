"""Markdown report from an executed evaluation + human review persistence."""
from __future__ import annotations

import json
from datetime import datetime

import pandas as pd

from database.document_repository import now_iso

METRICS = [("precision@5", "P@5"), ("recall@5", "R@5"), ("precision@10", "P@10"), ("recall@10", "R@10"), ("mrr", "MRR"), ("doc_coverage@5", "DocCov@5"),
           ("evidence_coverage@5", "EvCov@5"), ("citation_coverage", "CiteCov"), ("citation_correctness", "CiteCorrect"), ("completeness", "Complete"),
           ("faithfulness", "Faithful*"), ("unsupported_claim_rate", "Unsupp"), ("correct_refusal", "Refusal✓"), ("retrieval_latency_ms", "Retr ms"),
           ("graph_latency_ms", "Graph ms")]


def load_results(svc) -> dict | None:
    p = svc.paths.exports / "evaluation_results.json"
    return json.loads(p.read_text()) if p.exists() else None


def table_by_mode(result: dict) -> pd.DataFrame:
    df = pd.DataFrame(result["by_mode"]).set_index("mode")
    return df[[m for m, _ in METRICS if m in df.columns]].rename(columns=dict(METRICS)).round(3)


def write_report(svc, result: dict) -> str:
    t = table_by_mode(result)
    gv = pd.DataFrame(result["graph_vs_hybrid"])
    counts = gv.graph_vs_hybrid.value_counts().to_dict() if len(gv) else {}
    md = [f"# RAG comparison report\n", f"_Generated {datetime.now():%Y-%m-%d %H:%M}. {result['n_questions']} benchmark questions on the synthetic corpus._\n",
          f"- Embedding backend: **{result['embedding_backend']}** · vector store: **{result['vector_store']}** · answers: **{result['generation']}**",
          f"- Peak Python memory per mode (tracemalloc, MB): {result['peak_python_memory_mb']}\n", "## Aggregate metrics (mean over questions)\n",
          t.to_markdown() if hasattr(t, "to_markdown") and _has_tabulate() else "```\n" + t.to_string() + "\n```",
          "\n\\* Faithfulness is a lexical proxy (see docs/rag_evaluation.md). Unanswerable questions only contribute to the refusal metric; answerable ones to the rest.\n",
          f"## Graph-enhanced vs Hybrid, per question\n\nGraph better: **{counts.get('better', 0)}** · tie: **{counts.get('tie', 0)}** · graph worse: **{counts.get('worse', 0)}**\n",
          "### Questions where graph-enhanced retrieval did NOT improve on hybrid\n"]
    worse = gv[gv.graph_vs_hybrid == "worse"]
    md.append(("```\n" + worse.round(3).to_string(index=False) + "\n```") if len(worse) else "None in this run.")
    md.append("\n### By question type (graph vs hybrid vs vector)\n")
    md.append("```\n" + pd.DataFrame(result["by_type"]).pivot(index="type", columns="mode", values="recall@5").round(3).to_string() + "\n```")
    md.append("\n## Caveats\n\n- The corpus is small, synthetic and written by the same project that generated the questions; results show relative behaviour of the methods, not real-world accuracy.\n"
              "- With the LSA fallback embedding the vector retriever is weaker than a neural model; re-run on your Mac with `sentence-transformers` installed and compare.\n"
              "- Differences of a few hundredths on 40 questions are within noise; use the per-question CSV before drawing conclusions.\n")
    text = "\n".join(md)
    (svc.paths.reports / "rag_comparison.md").write_text(text)
    return text


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def save_review(db, question_id: str, mode: str, rating: int, notes: str) -> None:
    db.execute("INSERT INTO human_reviews(question_id, mode, rating, notes, created_at) VALUES(?,?,?,?,?)", (question_id, mode, int(rating), notes, now_iso()))


def review_summary(db) -> pd.DataFrame:
    return pd.DataFrame(db.query("SELECT mode, COUNT(*) n, ROUND(AVG(rating),2) mean_rating FROM human_reviews GROUP BY mode"))
