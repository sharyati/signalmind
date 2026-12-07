"""Shared test fixtures (no pytest fixtures, so tests also run under a plain runner)."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import pytest
    skip = pytest.skip
    class Skip(Exception): pass
except ImportError:  # pragma: no cover
    class Skip(Exception): pass
    def skip(msg): raise Skip(msg)

_ENV = {}


def get_env():
    """Full pipeline on the synthetic corpus, built once per test session (LSA embeddings + NumPy vector store: no downloads)."""
    if "svc" not in _ENV:
        from scripts.generate_sample_data import generate
        from services import build_services, run_full_pipeline
        d = tempfile.mkdtemp(prefix="sm_test_")
        svc = build_services(d, {"vector_backend": "numpy", "embedding_backend": "lsa", "llm_enabled": False})
        generate(svc.paths.sample_corpus)
        run_full_pipeline(svc, svc.paths.sample_corpus, write_reports=False)
        _ENV["svc"] = svc
    return _ENV["svc"]


def fresh_env(files: dict[str, str | bytes], process: bool = True):
    """Tiny isolated environment from {filename: content}."""
    from services import build_services, run_full_pipeline
    d = Path(tempfile.mkdtemp(prefix="sm_small_"))
    src = d / "in"; src.mkdir()
    for name, content in files.items():
        (src / name).write_bytes(content if isinstance(content, bytes) else content.encode())
    svc = build_services(d / "data", {"vector_backend": "numpy", "embedding_backend": "lsa", "llm_enabled": False})
    out = run_full_pipeline(svc, src, write_reports=False) if process else None
    return svc, out


class FakeModels:
    """Stands in for a ready Ollama model so LLM paths can be tested without Ollama."""
    def __init__(self, text: str):
        self.text, self.calls = text, 0
    def status(self): return {"ready": True, "message": "fake", "models": [], "installed": True, "running": True, "selected": "fake"}
    def generate(self, system, prompt, json_mode=False):
        self.calls += 1
        return self.text, {"model": "fake", "seconds": 0.0}


def raises(exc, fn, *a, **k) -> bool:
    try:
        fn(*a, **k)
    except exc:
        return True
    return False
