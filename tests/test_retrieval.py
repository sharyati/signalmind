from retrieval.bm25_retriever import BM25Retriever, expand_query, tokenize
from retrieval.hybrid_retriever import dedupe_chunks, rrf_fuse
from retrieval.vector_store import NumpyVectorStore, sync_store
from tests.helpers import FakeModels, fresh_env, get_env
import numpy as np


def test_bm25_synonym_expansion_finds_related_terms():
    svc = get_env()
    q = "What happened to semiconductor manufacturing capacity?"
    assert "fab" in expand_query(tokenize(q)) and "wafer" in expand_query(tokenize(q))
    assert svc.retrieval.bm25.search(q, 5)


def test_vector_hybrid_graph_all_return_results_with_citations_fields():
    svc = get_env()
    for mode in ("vector", "hybrid", "graph"):
        r = svc.retrieval.retrieve("microcontroller shortage Ardent Motors", mode, 5)
        assert r.chunks and all({"chunk_id", "text", "meta", "score"} <= set(c) for c in r.chunks)
        assert len({c["chunk_id"] for c in r.chunks}) == len(r.chunks)


def test_syndicated_copies_are_deduplicated_in_results():
    svc = get_env()
    r = svc.retrieval.retrieve("Several automakers cut production because of a shortage of microcontrollers", "hybrid", 10)
    titles = [c["meta"]["document_title"] for c in r.chunks]
    assert sum("chip shortage" in t.lower() or "automakers cut" in t.lower() or "carmakers" in t.lower() for t in titles) <= 1


def test_graph_mode_returns_relationships_and_edge_kinds():
    svc = get_env()
    r = svc.retrieval.retrieve("Which industries are affected by the microcontroller shortage?", "graph", 5)
    assert r.relationships and all("kind" in x for x in r.relationships)


def test_metadata_filtering():
    svc = get_env()
    r = svc.retrieval.retrieve("shortage", "vector", 10, {"date_from": "2026-06-01"})
    assert r.chunks and all(c["meta"]["publication_date"] >= "2026-06-01" for c in r.chunks)
    assert not svc.retrieval.retrieve("shortage", "vector", 10, {"date_from": "2030-01-01"}).chunks


def test_empty_query_and_empty_corpus():
    svc, _ = fresh_env({}, process=False)
    assert svc.retrieval.retrieve("anything", "hybrid", 5).chunks == []
    assert get_env().retrieval.bm25.search("the of and", 5) == []


def test_rrf_fusion_rewards_agreement():
    a = [{"chunk_id": "x", "score": 1, "text": "t", "meta": {}}, {"chunk_id": "y", "score": 0.5, "text": "t2", "meta": {}}]
    b = [{"chunk_id": "y", "score": 9, "text": "t2", "meta": {}}, {"chunk_id": "z", "score": 8, "text": "t3", "meta": {}}]
    assert rrf_fuse({"v": a, "b": b})[0]["chunk_id"] == "y"


def test_numpy_store_upsert_delete_filter(tmp_path=None):
    import tempfile, pathlib
    s = NumpyVectorStore(pathlib.Path(tempfile.mkdtemp()) / "s.npz")
    v = np.eye(3, dtype="float32")
    s.upsert(["a", "b", "c"], v, ["ta", "tb", "tc"], [{"document_id": "D1", "pub_ord": 5}, {"document_id": "D2", "pub_ord": 9}, {"document_id": "D2", "pub_ord": 1}])
    assert s.query(v[1], 1)[0]["chunk_id"] == "b" and s.count() == 3
    assert [h["chunk_id"] for h in s.query(v[1], 3, {"doc_ids": ["D1"]})] == ["a"]
    sync_store(s, ["a"], v[:1], ["ta"], [{"document_id": "D1", "pub_ord": 5}])
    assert s.count() == 1
    assert NumpyVectorStore(s.path).count() == 1  # persisted


def test_insufficient_evidence_for_out_of_corpus_questions():
    svc = get_env()
    for q in ("What was Aurelia Semiconductor's revenue in Brazil in 2024?", "How many employees does Tessera Materials have in Chile?"):
        a = svc.answers.generate(q, svc.retrieval.retrieve(q, "hybrid", 8), use_llm=False)
        assert not a.sufficient_evidence and a.generation_method == "rule:insufficient-evidence" and not a.citations


def test_llm_unavailable_uses_labelled_fallback():
    svc = get_env()
    q = "Why did Ardent Motors warn about production?"
    a = svc.answers.generate(q, svc.retrieval.retrieve(q, "hybrid", 8), use_llm=True)
    assert a.sufficient_evidence and "no LLM used" in a.generation_method and a.citations
