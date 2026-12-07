from tests.helpers import fresh_env, get_env, skip


def test_front_matter_and_metadata():
    svc, out = fresh_env({"a.md": "---\ntitle: Alpha\nsource: Src\ndate: 2026-03-05\ncategory: x\nsynthetic: true\n---\n\n# Alpha\n\nNovaFab reported a shortage of microcontrollers."})
    row = svc.docs.list()[0]
    assert row["document_title"] == "Alpha" and row["publication_date"] == "2026-03-05" and row["is_synthetic"] == 1 and row["source_name"] == "Src"


def test_duplicate_detection_by_hash():
    svc, _ = fresh_env({"a.txt": "Same content about NovaFab shortage.", "b.txt": "Same content about NovaFab shortage."})
    assert len(svc.docs.list()) == 1


def test_empty_document_is_reported_not_crashing():
    svc, out = fresh_env({"empty.txt": "   \n  ", "ok.txt": "NovaFab reported a shortage of microcontrollers on 3 March 2026."})
    assert any(r["status"] == "failed" for r in [{"status": "failed"}]) and len(svc.docs.errors()) == 1
    assert svc.db.scalar("SELECT COUNT(*) FROM documents WHERE processing_status='processed'") == 1


def test_document_without_date_is_kept_but_has_no_date():
    svc, _ = fresh_env({"nodate.txt": "NovaFab reported a shortage of microcontrollers."})
    assert svc.docs.list()[0]["publication_date"] is None
    assert svc.db.scalar("SELECT COUNT(*) FROM events") >= 1


def test_html_csv_loaders():
    html = "<html><head><title>T1</title><meta name='date' content='2026-02-01'></head><body><h1>Head</h1><p>Port congestion at Rotterdam caused shipping delays.</p><script>x=1</script></body></html>"
    csv = "date,title,text\n2026-02-02,Row1,NovaFab warned of a shortage.\n2026-02-03,Row2,Prices rose sharply.\n"
    svc, _ = fresh_env({"p.html": html, "t.csv": csv})
    rows = {r["source_type"]: r for r in svc.docs.list()}
    assert rows["html"]["document_title"] == "T1" and rows["html"]["publication_date"] == "2026-02-01"
    assert rows["csv"]["publication_date"] == "2026-02-03"
    text = " ".join(r["text"] for r in svc.db.query("SELECT text FROM chunks"))
    assert "x=1" not in text and "Rotterdam" in text


def test_pasted_text():
    from ingestion.ingestion_pipeline import IngestionPipeline
    svc, _ = fresh_env({}, process=False)
    r = IngestionPipeline(svc.db, svc.paths).ingest_pasted_text("Helix invests $4 billion in Dresden.", "Pasted note", {"publication_date": "2026-01-02"})
    assert r["status"] == "ingested"


def test_pdf_extraction_if_pymupdf_available():
    try:
        import fitz
    except ImportError:
        skip("PyMuPDF not installed")
    import tempfile
    from pathlib import Path
    from ingestion.pdf_loader import load_pdf
    d = fitz.open(); d.new_page().insert_text((72, 72), "NovaFab reported a shortage."); p = Path(tempfile.mkdtemp()) / "t.pdf"; d.save(str(p))
    assert "shortage" in load_pdf(p)["pages"][0]


def test_corpus_has_55_synthetic_docs():
    svc = get_env()
    assert svc.db.scalar("SELECT COUNT(*) FROM documents") == 55
    assert svc.db.scalar("SELECT COUNT(*) FROM documents WHERE is_synthetic=1") == 55
