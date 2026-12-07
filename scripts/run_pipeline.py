"""Reproducible end-to-end pipeline.
Examples:
  python scripts/run_pipeline.py                        # synthetic demo corpus -> data/
  python scripts/run_pipeline.py --input-dir ~/my_docs  # your own documents
  python scripts/run_pipeline.py --dataset-size 30 --seed 7 --force
  python scripts/run_pipeline.py --model llama3.2:3b    # use a locally installed Ollama model for hypothesis wording"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.generate_sample_data import generate  # noqa: E402
from services import build_services, run_full_pipeline  # noqa: E402


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-dir", default=None, help="folder of PDF/TXT/CSV/MD/HTML files (default: synthetic demo corpus)")
    ap.add_argument("--output-dir", default=None, help="data directory (default: ./data or $SIGNALMIND_DATA_DIR)")
    ap.add_argument("--model", default=None, help="installed Ollama model name (optional)")
    ap.add_argument("--force", action="store_true", help="reprocess documents that were already processed")
    ap.add_argument("--dataset-size", type=int, default=0, help="subset size of the synthetic corpus (0 = all 55)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--embedding-backend", default=None, choices=["auto", "sentence-transformers", "lsa"])
    ap.add_argument("--vector-backend", default=None, choices=["auto", "chroma", "numpy"])
    ap.add_argument("--no-reports", action="store_true")
    a = ap.parse_args(argv)
    over = {"random_seed": a.seed, **{k: v for k, v in {"llm_model": a.model, "embedding_backend": a.embedding_backend, "vector_backend": a.vector_backend}.items() if v}}
    svc = build_services(a.output_dir, over)
    inp = a.input_dir
    if not inp:
        generate(svc.paths.sample_corpus, a.dataset_size or None, a.seed)
        inp = svc.paths.sample_corpus
    print(f"Backends: {svc.backends_info()}")
    out = run_full_pipeline(svc, inp, force=a.force, progress=lambda f, m: print(f"[{f:4.0%}] {m}"), write_reports=not a.no_reports)
    print(json.dumps(out["steps"], indent=2, default=str))
    print(f"Done in {out['seconds']} s. Reports: {svc.paths.reports}")
    return out


if __name__ == "__main__":
    main()
