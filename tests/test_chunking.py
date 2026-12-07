from nlp.chunking import chunk_document, count_tokens
from nlp.text_cleaning import clean_text, split_sentences


def test_empty_and_whitespace():
    assert chunk_document("D", [""], 100, 10) == [] and chunk_document("D", ["  \n "], 100, 10) == []


def test_chunk_size_respected_and_overlap_present():
    text = " ".join(f"Sentence number {i} talks about semiconductor supply chains and delays." for i in range(120))
    ch = chunk_document("D", [text], 80, 20)
    assert len(ch) > 3 and all(c.n_tokens <= 80 + 2 for c in ch)
    assert ch[0].text.split(".")[-2].strip() in ch[1].text  # trailing sentence carried over


def test_sentences_not_split_mid_sentence():
    text = "Acme Inc. reported a 3.5% rise. Dr. Lee said so. " * 30
    for c in chunk_document("D", [text], 60, 10):
        assert c.text.endswith(".")


def test_very_long_single_sentence_is_split():
    ch = chunk_document("D", ["word " * 2000 + "."], 200, 20)
    assert len(ch) >= 10 and all(c.n_tokens <= 200 for c in ch)


def test_pages_and_sections_tracked():
    ch = chunk_document("D", ["# Intro\n\nFirst page text here.", "SECOND SECTION\n\nSecond page text."], 100, 10)
    assert [c.page for c in ch] == [1, 2] and ch[0].section == "Intro" and ch[1].section == "SECOND SECTION"


def test_cleaning_keeps_numbers_dates_and_fixes_hyphenation():
    t = clean_text("Output fell 18% on 3 Febru-\nary 2026.\n\nPage 3 of 10\n\nAll rights reserved")
    assert "18%" in t and "3 February 2026" in t and "Page 3" not in t and "rights" not in t


def test_sentence_splitter_abbreviations_and_decimals():
    assert len(split_sentences("Acme Corp. grew 3.5 percent in Q1. Prices rose.")) == 2


def test_chunk_ids_are_stable():
    a = chunk_document("DOC-1", ["One sentence here. Another sentence here."], 50, 5)
    b = chunk_document("DOC-1", ["One sentence here. Another sentence here."], 50, 5)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b] == ["DOC-1-C000"]
