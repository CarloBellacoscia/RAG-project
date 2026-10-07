from pathlib import Path

from app.core.config import get_settings
from app.core.generation import rag_pipeline
from app.core.generation.ollama_client import UngroundedAnswerError
from app.core.generation.rag_pipeline import (
    _expand_cross_references,
    _resolve_answer,
    confidence_level,
    resolve_document_name,
)
from app.core.generation.schema import RagAnswerDraft, SourcedText
from app.core.ingestion.db import get_connection, record_ingestion
from app.core.retrieval.hybrid_retrieval import RetrievedChunk


def _chunk(chunk_id: str, text: str, doc_id: str = "manuale", **extra_metadata) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=chunk_id, text=text, metadata={"doc_id": doc_id, **extra_metadata}, score=0.0)


def test_resolve_answer_gives_each_step_the_citations_of_its_sources() -> None:
    tastiera = _chunk("c1", "Premere [CL].", section_path="1.5 TASTIERA 40 TASTI", page_start=8, page_label_start=8)
    dgfe = _chunk("c2", "Premere [CONTANTI].", section_path="2.2 GIORNALE ELETTRONICO", page_start=12, page_label_start=12)
    draft = RagAnswerDraft(
        form="procedura",
        intro=SourcedText(text="Serve quando il display lo chiede.", sources=["S2"]),
        steps=[
            SourcedText(text="Premi [CL].", sources=["S1"]),
            SourcedText(text="Premi [CONTANTI].", sources=["S2", "S1"]),
        ],
    )

    answer = _resolve_answer(draft, [(tastiera, 0.9), (dgfe, 0.6)], get_settings())

    assert [(s.kind, s.order) for s in answer.steps] == [("intro", 0), ("step", 1), ("step", 2)]
    assert [c.section_title for c in answer.steps[1].citations] == ["1.5 TASTIERA 40 TASTI"]
    assert [c.page for c in answer.steps[2].citations] == [12, 8]
    assert {c.section_title for c in answer.citations} == {"1.5 TASTIERA 40 TASTI", "2.2 GIORNALE ELETTRONICO"}
    assert answer.answer_text == "Serve quando il display lo chiede.\n1. Premi [CL].\n2. Premi [CONTANTI]."
    assert answer.confidence == 0.9
    assert answer.confidence_level == "alta"


def test_citation_shows_the_printed_page_and_links_to_the_pdf_page() -> None:
    # Pagina stampata 13 all'indice 13 del PDF: il visualizzatore PDF conta da 1, quindi #page=14.
    dgfe = _chunk("c1", "testo", doc_id="printf", section_path="2.2.1 DGFE", page_start=13, page_label_start=13)
    draft = RagAnswerDraft(steps=[SourcedText(text="Estrai la MMC.", sources=["S1"])])

    citation = _resolve_answer(draft, [(dgfe, 0.9)], get_settings()).steps[0].citations[0]

    assert (citation.page, citation.page_link) == (13, "/api/documents/printf#page=14")


def test_document_name_comes_from_the_ingestion_registry() -> None:
    assert resolve_document_name("printf") == "printf"  # non ancora indicizzato
    conn = get_connection()
    record_ingestion(conn, "printf", "1", "hash", "2026-09-27T20:00:00+00:00", Path("/manuali/printf-manuale.pdf"))
    conn.close()

    assert resolve_document_name("printf") == "printf-manuale.pdf"


def test_resolve_answer_collects_compliance_notices_of_cited_sections() -> None:
    notes = [
        {"kind": "manuale", "text": "Non modificare la DATA", "source_section": "3.11 DATA/ORA", "source_page": 23, "source_pdf_page": 24},
        {"kind": "fiscale", "text": "Manuale del 2012: verificare la normativa vigente."},
    ]
    data_ora = _chunk("c1", "Premere [CONTANTI].", section_path="3.11 DATA/ORA", page_start=23, compliance_notes=notes)
    rotolo = _chunk("c2", "Premere [CL].", section_path="2.1 ROTOLO", page_start=11)
    draft = RagAnswerDraft(
        steps=[SourcedText(text="Premi [CONTANTI].", sources=["S1"]), SourcedText(text="Premi [CL].", sources=["S2"])]
    )

    answer = _resolve_answer(draft, [(data_ora, 0.95), (rotolo, 0.9)], get_settings())

    assert [n.kind for n in answer.compliance_notes] == ["fiscale", "manuale"]
    assert answer.compliance_notes[1].citation.page_link == "/api/documents/manuale#page=24"
    assert answer.compliance_warning == (
        "Operazione fiscale: Manuale del 2012: verificare la normativa vigente. · Non modificare la DATA"
    )


def test_resolve_answer_without_notes_in_cited_sections_has_no_warning() -> None:
    notes = [{"kind": "fiscale", "text": "Operazione fiscale."}]
    cited = _chunk("c1", "Premere [CL].", section_path="2.1 ROTOLO", page_start=11)
    not_cited = _chunk("c2", "testo", section_path="6.1 CHIUSURA", page_start=59, compliance_notes=notes)
    draft = RagAnswerDraft(steps=[SourcedText(text="Premi [CL].", sources=["S1"])])

    answer = _resolve_answer(draft, [(cited, 0.9), (not_cited, 0.8)], get_settings())

    assert (answer.compliance_notes, answer.compliance_warning) == ([], None)


def test_confidence_level_thresholds() -> None:
    settings = get_settings()
    assert confidence_level(0.95, False, settings)[0] == "alta"
    assert confidence_level(0.7, False, settings)[0] == "media"
    assert confidence_level(0.3, False, settings)[0] == "bassa"
    # Il chunk del codice errore trovato per corrispondenza esatta: alta anche con punteggio basso.
    assert confidence_level(0.14, True, settings)[0] == "alta"


def test_resolve_answer_attaches_figure_images_to_the_step_that_mentions_them() -> None:
    images = [
        {"image_id": "printf_p11_0", "page": 11, "bbox": [0, 0, 1, 1], "description": "apertura coperchio (vedi fig.1)"},
        {"image_id": "printf_p11_1", "page": 11, "bbox": [0, 0, 1, 1], "description": "inserire il rotolo (vedi fig.2)"},
    ]
    rotolo = _chunk("c1", "testo", doc_id="printf", section_path="2.1 ROTOLO", page_start=11, page_end=11, images=images)
    draft = RagAnswerDraft(
        steps=[
            SourcedText(text="Apri il coperchio (vedi fig.1).", sources=["S1"]),
            SourcedText(text="Inserisci il rotolo (vedi fig.2).", sources=["S1"]),
        ]
    )

    answer = _resolve_answer(draft, [(rotolo, 0.9)], get_settings())

    assert [[img.image_id for img in s.images] for s in answer.steps] == [["printf_p11_0"], ["printf_p11_1"]]


def test_resolve_answer_keeps_model_chosen_images_at_answer_level_only() -> None:
    # Le immagini scelte dal modello senza che un passo le nomini non vanno su ogni passo.
    images = [{"image_id": "printf_p11_0", "page": 11, "bbox": [0, 0, 1, 1], "description": "vano rotolo"}]
    rotolo = _chunk("c1", "testo", doc_id="printf", section_path="2.1 ROTOLO", page_start=11, page_end=11, images=images)
    draft = RagAnswerDraft(
        steps=[SourcedText(text="Apri il coperchio.", sources=["S1"]), SourcedText(text="Chiudi.", sources=["S1"])],
        image_ids=["printf_p11_0", "inventata"],
    )

    answer = _resolve_answer(draft, [(rotolo, 0.9)], get_settings())

    assert [s.images for s in answer.steps] == [[], []]
    assert [img.image_id for img in answer.images] == ["printf_p11_0"]


def _patch_retrieval(monkeypatch, chunk: RetrievedChunk) -> None:
    monkeypatch.setattr(rag_pipeline, "search_query", lambda q, settings=None: q)
    monkeypatch.setattr(rag_pipeline, "hybrid_retrieve", lambda q, settings=None: [chunk])
    monkeypatch.setattr(rag_pipeline, "find_clarification", lambda q, ranked, settings=None: None)
    monkeypatch.setattr(rag_pipeline, "extract_error_code", lambda q: None)
    monkeypatch.setattr(rag_pipeline, "try_label_lookup", lambda q, settings=None: None)
    monkeypatch.setattr(rag_pipeline, "needs_disambiguation", lambda results, settings=None: False)
    monkeypatch.setattr(rag_pipeline, "rerank", lambda q, results, top_k=None, settings=None: [(chunk, 0.9)])
    monkeypatch.setattr(rag_pipeline, "_expand_cross_references", lambda reranked, settings, error_code=None: reranked)


def test_answer_query_falls_back_when_the_answer_is_not_grounded(monkeypatch) -> None:
    # Se anche dopo i nuovi tentativi la risposta cita elementi assenti dai frammenti,
    # l'utente riceve il fallback: nessuna citazione viene creata dal codice.
    chunk = _chunk("c1", "Premere [CL].", doc_id="printf", section_path="2.2 GIORNALE ELETTRONICO", page_start=12)
    _patch_retrieval(monkeypatch, chunk)

    def ungrounded(q, chunks, settings=None, notes=None, rescue_fallback=False):
        raise UngroundedAnswerError("passo 1: tasto subtotale non compare nei frammenti S1")

    monkeypatch.setattr(rag_pipeline, "generate_answer", ungrounded)

    answer, _timing = rag_pipeline._answer_query("domanda qualsiasi", get_settings())

    assert answer.fallback is not None
    assert answer.fallback.reason == "ungrounded"
    assert answer.steps == []
    assert answer.citations == []


def test_expand_cross_references_adds_referenced_section(monkeypatch) -> None:
    calls = []

    def fake_fetch(doc_id, section_number, settings=None):
        calls.append((doc_id, section_number))
        return [_chunk("rotolo-1", "1) premere il tasto di apertura coperchio")]

    monkeypatch.setattr(rag_pipeline, "fetch_section_chunks", fake_fetch)
    errori = _chunk("errori", "E60 FINE CARTA: sostituire il rotolo come spiegato nel cap. 2.1")

    expanded = _expand_cross_references([(errori, 0.4)], get_settings())

    assert calls == [("manuale", "2.1")]
    assert [(c.chunk_id, s) for c, s in expanded] == [("errori", 0.4), ("rotolo-1", 0.4)]


def test_expand_cross_references_skips_chunks_already_in_context(monkeypatch) -> None:
    errori = _chunk("errori", "vedi capitolo 2.1")
    monkeypatch.setattr(rag_pipeline, "fetch_section_chunks", lambda *a, **k: [errori])

    expanded = _expand_cross_references([(errori, 0.4)], get_settings())

    assert [c.chunk_id for c, _ in expanded] == ["errori"]


def test_expand_cross_references_without_references_is_noop(monkeypatch) -> None:
    monkeypatch.setattr(rag_pipeline, "fetch_section_chunks", lambda *a, **k: [_chunk("x", "")])
    reranked = [(_chunk("a", "premere il tasto [CL]"), 0.9)]

    assert _expand_cross_references(reranked, get_settings()) == reranked


def test_expand_cross_references_follows_only_the_asked_error_code(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(rag_pipeline, "fetch_section_chunks", lambda doc_id, n, settings=None: calls.append(n) or [])
    table = _chunk("errori", "E11 ERRORE DATA vedi cap. 5.3\nE60 FINE CARTA vedi cap. 2.1\nE70 COPERCHIO APERTO")

    _expand_cross_references([(table, 0.4)], get_settings(), error_code="E11")

    assert calls == ["5.3"]


def test_unknown_error_code_is_removed_from_the_rerank_query_and_reported(monkeypatch) -> None:
    # "C12" non è nel manuale: il reranker valuta la domanda senza il codice e l'utente lo sa.
    chunk = _chunk("c1", "E60: FINE CARTA", doc_id="printf", section_path="7 LISTA MESSAGGI DI ERRORE", page_start=64)
    _patch_retrieval(monkeypatch, chunk)
    monkeypatch.setattr(rag_pipeline, "extract_error_code", lambda q: "C12")
    monkeypatch.setattr(rag_pipeline, "try_direct_lookup", lambda code, settings=None: None)
    seen = []
    monkeypatch.setattr(rag_pipeline, "rerank", lambda q, results, top_k=None, settings=None: seen.append(q) or [(chunk, 0.1)])

    answer, _timing = rag_pipeline._answer_query("Ho l'errore C12 carta esaurita, cosa faccio?", get_settings())

    assert seen == ["Ho l'errore carta esaurita, cosa faccio?"]
    assert answer.fallback.reason == "low_confidence"
    assert answer.query_notes and "C12 non compare nel manuale" in answer.query_notes[0]


def test_ambiguous_operation_asks_which_one_with_ready_questions(monkeypatch) -> None:
    from app.core.retrieval.clarification import Clarification

    chunk = _chunk("c1", "Il tasto [STORNO]...", doc_id="printf", section_path="4.10.3 OPERAZIONE DI STORNO", page_start=44)
    _patch_retrieval(monkeypatch, chunk)
    options = ["Come storno un articolo?", "Come annullo tutto lo scontrino in corso?"]
    monkeypatch.setattr(
        rag_pipeline, "find_clarification", lambda q, ranked, settings=None: Clarification("Quale ti serve?", options)
    )

    answer, _timing = rag_pipeline._answer_query("Come faccio uno storno?", get_settings())

    assert answer.fallback.reason == "disambiguation"
    assert (answer.fallback.clarification_question, answer.fallback.related_faqs) == ("Quale ti serve?", options)


def test_answer_query_asks_for_rescue_only_when_retrieval_is_strong(monkeypatch) -> None:
    chunk = _chunk("c1", "Premere [CL].", doc_id="printf", section_path="2.2 GIORNALE ELETTRONICO", page_start=12)
    _patch_retrieval(monkeypatch, chunk)  # rerank finto a 0,9
    seen = []

    def spy(q, chunks, settings=None, notes=None, rescue_fallback=False):
        seen.append(rescue_fallback)
        raise ValueError("stop")

    monkeypatch.setattr(rag_pipeline, "generate_answer", spy)
    rag_pipeline._answer_query("domanda", get_settings())
    # Sotto la soglia del rescue (0,6) ma sopra quella con cui si decide di rispondere (0,3).
    monkeypatch.setattr(rag_pipeline, "rerank", lambda q, results, top_k=None, settings=None: [(chunk, 0.4)])
    rag_pipeline._answer_query("domanda", get_settings())

    assert seen == [True, False]


def test_resolve_answer_adds_the_model_warnings_with_the_citation_of_their_source() -> None:
    notes = [{"kind": "fiscale", "text": "Operazione fiscale."}]
    chunk = _chunk("c1", "Non rimuovere la MMC. Premere [CL].", section_path="2.2 DGFE", page_start=12, page_label_start=12, compliance_notes=notes)
    draft = RagAnswerDraft(
        steps=[SourcedText(text="Premi [CL].", sources=["S1"])],
        warnings=[
            SourcedText(text="Non rimuovere la MMC.", sources=["S1"]),
            SourcedText(text="non rimuovere la  MMC", sources=["S1"]),  # già detta: non si ripete
            SourcedText(text="Operazione fiscale.", sources=["S1"]),  # già tra le fisse: non si ripete
        ],
    )

    answer = _resolve_answer(draft, [(chunk, 0.9)], get_settings())

    assert [(n.kind, n.text) for n in answer.compliance_notes] == [("fiscale", "Operazione fiscale."), ("modello", "Non rimuovere la MMC.")]
    assert answer.compliance_notes[1].citation.page == 12


def test_resolve_answer_skips_a_model_warning_already_written_in_the_answer() -> None:
    chunk = _chunk("c1", "Il reso non può superare il subtotale. Premere [CL].", section_path="4.9 RESO", page_start=42)
    draft = RagAnswerDraft(
        steps=[SourcedText(text="Premi [CL]. Se il reso supera il subtotale non si può chiudere lo scontrino.", sources=["S1"])],
        closing=SourcedText(text="Il reso non può superare il subtotale.", sources=["S1"]),
        warnings=[
            SourcedText(text="Il reso non può superare il subtotale.", sources=["S1"]),  # già nella chiusura
            SourcedText(text="Solo il tecnico autorizzato può sostituire la batteria.", sources=["S1"]),
        ],
    )

    answer = _resolve_answer(draft, [(chunk, 0.9)], get_settings())

    assert [n.text for n in answer.compliance_notes] == ["Solo il tecnico autorizzato può sostituire la batteria."]
