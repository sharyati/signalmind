"""Central configuration: paths + user-tunable settings (persisted to <data>/settings.json)."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
APP_NAME = "SIGNALMIND"
APP_SUBTITLE = "AI-Powered Intelligence Discovery and Early Warning System"


class Paths:
    """All on-disk locations. The data directory is separate from source code and relocatable
    with the SIGNALMIND_DATA_DIR environment variable."""

    def __init__(self, root: str | Path | None = None):
        self.root = Path(root or os.environ.get("SIGNALMIND_DATA_DIR") or PROJECT_ROOT / "data").expanduser().resolve()
        self.uploads = self.root / "uploads"
        self.sample_corpus = self.root / "sample_corpus"
        self.processed = self.root / "processed"
        self.embeddings = self.root / "embeddings"
        self.graphs = self.root / "graphs"
        self.exports = self.root / "exports"
        self.db = self.root / "signalmind.db"
        self.settings_file = self.root / "settings.json"
        self.graph_file = self.graphs / "knowledge_graph.json"
        self.chroma_dir = self.embeddings / "chroma"
        self.numpy_store = self.embeddings / "numpy_store.npz"
        self.reports = PROJECT_ROOT / "reports"

    def ensure(self) -> "Paths":
        for p in (self.root, self.uploads, self.sample_corpus, self.processed, self.embeddings, self.graphs, self.exports):
            p.mkdir(parents=True, exist_ok=True)
        return self


@dataclass
class Settings:
    # chunking (tokens are approximated by whitespace-delimited words; see docs/methodology.md)
    chunk_size_tokens: int = 500
    chunk_overlap_tokens: int = 75
    # retrieval
    top_k: int = 8
    graph_depth: int = 2
    rrf_k: int = 60
    hybrid_vector_weight: float = 1.0
    hybrid_bm25_weight: float = 1.0
    min_evidence_coverage: float = 0.34
    # embeddings / vector store ("auto" picks the best backend that is installed)
    embedding_backend: str = "auto"  # auto | sentence-transformers | lsa
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    vector_backend: str = "auto"  # auto | chroma | numpy
    # local LLM (Ollama). Empty model name = LLM not selected -> extractive fallback.
    llm_host: str = "http://localhost:11434"
    llm_model: str = ""
    llm_enabled: bool = True
    temperature: float = 0.2
    num_ctx: int = 4096
    max_output_tokens: int = 700
    # trend / anomaly detection
    rolling_window: int = 4
    min_periods: int = 6
    zscore_threshold: float = 2.0
    isolation_contamination: float = 0.1
    min_independent_sources: int = 2
    min_signal_docs: int = 3
    dedup_similarity: float = 0.85
    random_seed: int = 42

    @classmethod
    def load(cls, paths: Paths) -> "Settings":
        s = cls()
        if paths.settings_file.exists():
            try:
                raw = json.loads(paths.settings_file.read_text())
                known = {f.name for f in fields(cls)}
                for k, v in raw.items():
                    if k in known:
                        setattr(s, k, v)
            except (json.JSONDecodeError, OSError):
                pass
        return s

    def save(self, paths: Paths) -> None:
        paths.ensure()
        paths.settings_file.write_text(json.dumps(asdict(self), indent=2))
