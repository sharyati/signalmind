import numpy as np

from nlp.embeddings import EmbeddingCache, LSABackend
from tests.helpers import skip


def test_lsa_backend_shapes_and_normalised():
    texts = ["chip shortage in taiwan", "port congestion rotterdam", "gallium export controls", "new fab in arizona", "price increase microcontrollers"] * 3
    b = LSABackend(None, dim=8).fit(texts)
    v = b.embed(texts[:4])
    assert v.shape[0] == 4 and np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)
    assert float(v[0] @ v[0]) > float(v[0] @ v[1])


def test_cache_does_not_recompute_unchanged_text():
    class Counting:
        calls = 0
        def embed(self, texts):
            Counting.calls += len(texts)
            return np.ones((len(texts), 4), "float32") / 2
    import tempfile, pathlib
    c = EmbeddingCache(pathlib.Path(tempfile.mkdtemp()) / "c.npz")
    c.embed(Counting(), ["a", "b"])
    _, new = c.embed(Counting(), ["a", "b", "c"])
    assert Counting.calls == 3 and new == 1
    assert EmbeddingCache(c.path).vecs.keys() == c.vecs.keys()  # persisted


def test_sentence_transformers_if_installed():
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        skip("sentence-transformers not installed")
    from nlp.embeddings import SentenceTransformerBackend
    try:
        b = SentenceTransformerBackend()
    except Exception as e:  # offline and model not cached
        skip(f"model unavailable: {e}")
    assert b.embed(["semiconductor shortage"]).shape[1] == 384
