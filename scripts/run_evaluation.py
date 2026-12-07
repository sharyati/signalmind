"""Run the 40-question RAG benchmark (needs the synthetic corpus processed). Writes reports/rag_comparison.md + data/exports/*."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.evaluation_report import table_by_mode, write_report  # noqa: E402
from evaluation.run_comparison import run_comparison  # noqa: E402
from scripts.generate_sample_data import generate  # noqa: E402
from services import build_services, run_full_pipeline  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--use-llm", action="store_true", help="generate answers with the local Ollama model (slow)")
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    svc = build_services(a.output_dir, {"llm_model": a.model} if a.model else None)
    if not (svc.paths.sample_corpus / "ground_truth.json").exists():
        generate(svc.paths.sample_corpus)
    if svc.db.scalar("SELECT COUNT(*) FROM documents WHERE processing_status='processed'") == 0:
        run_full_pipeline(svc, svc.paths.sample_corpus, progress=lambda f, m: print(f"[{f:4.0%}] {m}"))
    res = run_comparison(svc, use_llm=a.use_llm, progress=lambda f, m: print(f"[{f:4.0%}] {m}", end="\r"))
    write_report(svc, res)
    print(f"\nBackend: {res['embedding_backend']} | answers: {res['generation']}\n")
    print(table_by_mode(res).T.to_string())
