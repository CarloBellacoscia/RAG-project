import app.core.generation.rag_pipeline as rag_pipeline
from app.core.config import get_settings
from app.core.retrieval.hybrid_retrieval import RetrievedChunk


def _chunk(section: str, **metadata) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=section, text="testo", score=1.0, metadata={"doc_id": "printf", "section_path": section, **metadata})


def test_citation_shows_the_printed_page_range_of_the_chunk(monkeypatch) -> None:
    monkeypatch.setattr(rag_pipeline, "resolve_document_name", lambda doc_id, settings=None: "printf-manuale.pdf")
    two_pages = _chunk(
        "2.2.1 SOSTITUZIONE GIORNALE ELETTRONICO (DGFE)", page_start=13, page_end=14, page_label_start=13, page_label_end=14
    )
    one_page = _chunk("2.1 SOSTITUZIONE DEL ROTOLO", page_start=11, page_end=11, page_label_start=11, page_label_end=11)

    first = rag_pipeline._citation(two_pages, get_settings())
    second = rag_pipeline._citation(one_page, get_settings())

    assert (first.page, first.page_end) == (13, 14)
    assert first.page_link.endswith("#page=14")  # numerazione del visualizzatore PDF: stampata + 1
    assert (second.page, second.page_end) == (11, None)


def test_citation_of_a_chunk_without_printed_labels_falls_back_to_the_pdf_page(monkeypatch) -> None:
    # Indice costruito prima delle etichette di pagina: ripiego indice PDF + 1, cioè la pagina del
    # visualizzatore (di uno più alta della stampata). Si corregge reindicizzando (`scripts/ingest.py`).
    monkeypatch.setattr(rag_pipeline, "resolve_document_name", lambda doc_id, settings=None: "printf-manuale.pdf")
    old = _chunk("2.2.1 SOSTITUZIONE GIORNALE ELETTRONICO (DGFE)", page_start=13, page_end=14)

    citation = rag_pipeline._citation(old, get_settings())

    assert (citation.page, citation.page_end) == (14, 15)
