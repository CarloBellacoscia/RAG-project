"""Markup della chat: pannello della pagina del manuale e riferimenti che lo aprono (senza Ollama)."""
import re

import pytest
from fastapi.testclient import TestClient

from app.core.generation.schema import ChunkDetail, Citation, RagAnswer, RetrievedChunkScore, Step
from app.main import app

client = TestClient(app)  # senza context manager: niente avvio/precaricamento dei modelli

CITATION = Citation(
    document="printf-manuale.pdf",
    page=13,
    page_end=14,
    section_title="2.2.1 SOSTITUZIONE GIORNALE ELETTRONICO (DGFE)",
    page_link="/api/documents/printf#page=14",
)


def _answer() -> RagAnswer:
    return RagAnswer(
        answer_text="1. Estrarre la MMC.",
        form="procedura",
        steps=[Step(order=1, instruction="Estrarre la MMC.", citations=[CITATION])],
        citations=[CITATION],
        retrieved_chunks=[RetrievedChunkScore(chunk_id="c1", score=0.9)],
        confidence=0.9,
        confidence_level="alta",
    )


@pytest.fixture
def chat_html(monkeypatch: pytest.MonkeyPatch) -> str:
    detail = ChunkDetail(
        chunk_id="c1",
        document="printf-manuale.pdf",
        doc_version="1",
        chunk_type="procedure",
        section_title="2.2.1 SOSTITUZIONE GIORNALE ELETTRONICO (DGFE)",
        page_start=13,
        page_end=14,
        page_link="/api/documents/printf#page=14",
        text="testo del frammento",
    )
    monkeypatch.setattr("app.frontend.routes.answer_query", lambda question, **kwargs: _answer())
    monkeypatch.setattr("app.frontend.routes.get_chunk_detail", lambda chunk_id: detail)
    response = client.post("/chat", data={"question": "Come cambio la MMC?"})
    assert response.status_code == 200
    return response.text


def test_index_has_the_hidden_page_viewer_with_a_close_button() -> None:
    html = client.get("/").text
    assert re.search(r'<aside id="page-viewer"[^>]*\bhidden\b', html)
    assert 'id="page-viewer-close"' in html and 'aria-label="Chiudi la pagina del manuale"' in html
    assert 'id="page-viewer-img"' in html and 'id="page-viewer-open"' in html
    assert "a.page-link" in html  # lo script che apre il pannello


def test_every_link_to_a_manual_page_opens_the_viewer(chat_html: str) -> None:
    links = re.findall(r"<a [^>]*href=\"/api/documents/printf#page=14\"[^>]*>", chat_html)
    assert len(links) == 3  # riferimento del passo, elenco delle fonti, pannello «Perché»
    assert all('class="cite-chip page-link"' in link or 'class="page-link"' in link for link in links)
    assert all('target="_blank"' in link for link in links)  # senza JavaScript o con Ctrl-clic si apre il PDF


def test_links_carry_the_title_and_section_for_the_viewer_header(chat_html: str) -> None:
    assert 'data-title="printf-manuale.pdf · p.13-14"' in chat_html
    assert 'data-section="2.2.1 SOSTITUZIONE GIORNALE ELETTRONICO (DGFE)"' in chat_html


def test_link_attributes_are_escaped(monkeypatch: pytest.MonkeyPatch) -> None:
    hostile = CITATION.model_copy(update={"section_title": 'x" onmouseover="alert(1)'})
    answer = _answer().model_copy(update={"citations": [hostile], "steps": [Step(order=1, instruction="Passo.", citations=[hostile])]})
    monkeypatch.setattr("app.frontend.routes.answer_query", lambda question, **kwargs: answer)
    monkeypatch.setattr("app.frontend.routes.get_chunk_detail", lambda chunk_id: None)

    html = client.post("/chat", data={"question": "x"}).text

    assert 'onmouseover="alert(1)' not in html
    assert "&#34;" in html or "&quot;" in html


def test_chat_step_sources_hidden_until_toggle(chat_html: str) -> None:
    html = chat_html
    assert "Mostra fonti per passo" in html
    assert 'x-show="showStepSources"' in html
    assert "showStepSources: false" in html


def test_image_figure_links_to_the_page_with_its_box(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.core.generation.schema import ImageReference

    image = ImageReference(
        image_id="printf_p13_0",
        document="printf-manuale.pdf",
        page=13,
        bbox=(10.5, 20.0, 110.5, 220.0),
        description="Figura 1",
        page_link="/api/documents/printf#page=14",
    )
    answer = _answer().model_copy(update={"images": [image]})
    monkeypatch.setattr("app.frontend.routes.answer_query", lambda question, **kwargs: answer)
    monkeypatch.setattr("app.frontend.routes.get_chunk_detail", lambda chunk_id: None)

    html = client.post("/chat", data={"question": "Come cambio la MMC?"}).text

    link = re.search(r'<a class="img-locate page-link"[^>]*>', html)
    assert link, "manca il link «Vedi nella pagina»"
    assert 'href="/api/documents/printf#page=14"' in link.group(0)
    assert 'data-box="10.5,20.0,110.5,220.0"' in link.group(0)


def _events(body: str) -> list[tuple[str, dict]]:
    import json

    events = []
    for raw in body.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in raw.split("\n"))
        events.append((fields["event"], json.loads(fields["data"])))
    return events


def test_stream_sends_the_sources_first_and_then_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.core.retrieval.hybrid_retrieval import RetrievedChunk

    chunk = RetrievedChunk(
        chunk_id="c1",
        text="testo",
        metadata={"doc_id": "printf", "section_path": "2.2.1 SOSTITUZIONE", "page_start": 13, "page_label_start": 13},
        score=0.9,
    )

    def fake_answer(question, model_filter=None, on_context=None):
        assert model_filter == "PRINT! F"
        on_context([(chunk, 0.9)])
        return _answer()

    monkeypatch.setattr("app.frontend.routes.answer_query", fake_answer)
    monkeypatch.setattr("app.frontend.routes.get_chunk_detail", lambda chunk_id: None)

    response = client.post("/chat/stream", data={"question": "Come cambio la MMC?", "model_filter": "PRINT! F"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = _events(response.text)
    assert [name for name, _ in events] == ["sources", "answer"]
    sources_html, answer_html = events[0][1]["html"], events[1][1]["html"]
    assert "2.2.1 SOSTITUZIONE" in sources_html and "p.13" in sources_html
    assert "<a " not in sources_html and "page-link" not in sources_html  # solo testo grigio: i link arrivano con la risposta
    assert "Estrarre la MMC." in answer_html and "qa" in answer_html


def test_stream_sends_only_the_answer_when_retrieval_decides_the_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.core.generation.schema import FallbackSuggestion

    fallback = RagAnswer(
        answer_text="Non trovo.",
        fallback=FallbackSuggestion(related_faqs=[], clarification_question="Puoi riformulare?", reason="low_confidence"),
        retrieved_chunks=[],
        confidence=0.0,
    )
    monkeypatch.setattr("app.frontend.routes.answer_query", lambda question, **kwargs: fallback)

    events = _events(client.post("/chat/stream", data={"question": "x"}).text)

    assert [name for name, _ in events] == ["answer"]
    assert "Puoi riformulare?" in events[0][1]["html"]


def test_stream_reports_a_failure_as_an_error_event(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(question, **kwargs):
        raise RuntimeError("ollama giù")

    monkeypatch.setattr("app.frontend.routes.answer_query", boom)

    events = _events(client.post("/chat/stream", data={"question": "x"}).text)

    assert [name for name, _ in events] == ["error"]
    assert "non disponibile" in events[0][1]["message"]


def test_stream_still_answers_when_the_early_sources_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_answer(question, model_filter=None, on_context=None):
        on_context("non è una lista di frammenti")  # le fonti anticipate sono un di più
        return _answer()

    monkeypatch.setattr("app.frontend.routes.answer_query", fake_answer)
    monkeypatch.setattr("app.frontend.routes.get_chunk_detail", lambda chunk_id: None)

    assert [name for name, _ in _events(client.post("/chat/stream", data={"question": "x"}).text)] == ["answer"]


def test_index_submits_through_the_stream_route_and_no_longer_needs_htmx() -> None:
    html = client.get("/").text
    assert "/chat/stream" in html and 'id="question-form"' in html
    assert "htmx.org" not in html and "hx-post" not in html
