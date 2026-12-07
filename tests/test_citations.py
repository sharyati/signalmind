from retrieval.citation_manager import CitationManager
from tests.helpers import FakeModels, get_env
import copy


def _answer_with(svc, text, q="Why did Ardent Motors warn about production?"):
    from retrieval.answer_generator import AnswerGenerator
    gen = AnswerGenerator(svc.db, svc.settings, FakeModels(text))
    return gen.generate(q, svc.retrieval.retrieve(q, "hybrid", 6), use_llm=True)


def test_every_citation_maps_to_a_stored_chunk_and_excerpt():
    svc = get_env(); cm = CitationManager(svc.db)
    q = "Which companies reported delays because of the chip shortage?"
    a = svc.answers.generate(q, svc.retrieval.retrieve(q, "graph", 8), use_llm=False)
    assert a.citations
    for c in a.citations:
        cit = cm.build(c["label"], c["chunk_id"], c["excerpt"])
        assert cit and cm.is_valid(cit) and svc.db.query_one("SELECT 1 FROM chunks WHERE chunk_id=?", (c["chunk_id"],))


def test_fabricated_citation_is_rejected():
    svc = get_env(); cm = CitationManager(svc.db)
    assert cm.build("C1", "DOC-doesnotexist-C000") is None
    real = svc.db.query_one("SELECT chunk_id, document_id FROM chunks LIMIT 1")
    cit = cm.build("C1", real["chunk_id"])
    bad = copy.copy(cit); bad.excerpt = "This sentence never appeared in any document."
    assert cm.is_valid(cit) and not cm.is_valid(bad)
    wrong_doc = copy.copy(cit); wrong_doc.document_id = "DOC-0000000000"
    assert not cm.is_valid(wrong_doc)


def test_unknown_llm_markers_are_stripped_and_reported():
    svc = get_env()
    a = _answer_with(svc, "Ardent warned about a shortage [C1]. A made-up claim [C99].")
    assert "[C99]" not in a.text and a.generation_method == "ollama:fake" and any("Removed" in l for l in a.limitations)
    assert all(c["label"] != "C99" for c in a.citations)


def test_llm_insufficient_evidence_reply_is_respected():
    svc = get_env()
    a = _answer_with(svc, "INSUFFICIENT EVIDENCE")
    assert not a.sufficient_evidence


def test_marker_parser():
    assert CitationManager.markers("a [C1] b [C12] c [X3]") == ["C1", "C12"]
