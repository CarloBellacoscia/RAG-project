"""Route HTML della chat: `GET /` (pagina), `POST /chat/stream` (Server-Sent Events, usata dalla pagina) e `POST /chat`
(risposta in una volta). L'endpoint JSON resta `POST /api/query`.
"""
import json
import queue
import re
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

import structlog
from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from markupsafe import Markup, escape

from app.api.routes.chunks import get_chunk_detail
from app.core.config import Settings, get_settings
from app.core.generation.grounding import _FIG_REF_RE, _FIGURA_CAPTION_RE
from app.core.generation.rag_pipeline import answer_query, context_citations
from app.core.generation.schema import ChunkDetail, Citation, ImageReference, RagAnswer
from app.core.observability.audit import audit_answer
from app.core.observability.request_log import log_answered
from app.core.observability.tracing import trace

FRONTEND_DIR = Path(__file__).parent
TEMPLATES_DIR = FRONTEND_DIR / "templates"
STATIC_DIR = FRONTEND_DIR / "static"

router = APIRouter(tags=["frontend"])
logger = structlog.get_logger(__name__)
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
# Un template modificato si vede senza riavviare il server
templates.env.auto_reload = True


def _extract_figura_captions(text: str) -> dict[int, str]:
    """Didascalie "Figura N – ..." trovate nel testo grezzo di un chunk, per numero di figura."""
    captions: dict[int, str] = {}
    for m in _FIGURA_CAPTION_RE.finditer(text):
        caption = " ".join(m.group(2).split())
        captions.setdefault(int(m.group(1)), caption)
    return captions


def _build_fig_caption_index(why_panel: list[tuple[ChunkDetail, float]]) -> dict[int, str]:
    """Mappa numero di figura -> didascalia "Figura N – ..." trovata nei chunk recuperati."""
    captions: dict[int, str] = {}
    for chunk, _ in why_panel:
        for n, caption in _extract_figura_captions(chunk.text).items():
            captions.setdefault(n, caption)
    return captions


_PARENTHETICAL_FIG_MENTION_RE = re.compile(r"\(\s*vedi\s+fig(?:ura)?\.?\s*\d*\s*\)", re.IGNORECASE)
_LEADING_ENUM_MARKER_RE = re.compile(r"^\s*\d{1,2}[.)]\s+")


def _clean_image_description(text: str) -> str:
    """Didascalia di prossimità ripulita da "(vedi fig.N)", numerazioni residue e spazi prima della punteggiatura."""
    segments = []
    for segment in text.split(" · "):
        segment = _PARENTHETICAL_FIG_MENTION_RE.sub("", segment)
        segment = _LEADING_ENUM_MARKER_RE.sub("", segment)
        segment = re.sub(r"\s+([,.;:])", r"\1", segment)  # spazio residuo prima della punteggiatura
        segment = " ".join(segment.split())
        if segment:
            segments.append(segment)
    return " · ".join(segments)


def _resolve_image_caption(img: ImageReference, fig_caption_index: dict[int, str]) -> str | None:
    """Didascalia di un'immagine: "Figura N – …" se il testo dei chunk la contiene, altrimenti la descrizione ripulita."""
    match = _FIG_REF_RE.search(img.description or "")
    if match:
        caption = fig_caption_index.get(int(match.group(1)))
        if caption:
            return caption
    return _clean_image_description(img.description) if img.description else img.description


def _build_fig_index(images: list[ImageReference]) -> dict[int, ImageReference]:
    """Numero di figura -> immagine della risposta, per il tooltip delle menzioni "fig.N"."""
    index: dict[int, ImageReference] = {}
    for img in images:
        m = _FIG_REF_RE.search(img.description or "")
        if m:
            index.setdefault(int(m.group(1)), img)
    return index


def _render_instruction_html(
    text: str,
    fig_index: dict[int, ImageReference],
    fig_caption_index: dict[int, str],
) -> Markup:
    """Il testo di un passo in HTML escapato, con le menzioni "fig.N" in uno span con tooltip (didascalia e pagina)."""
    pieces: list[str] = []
    last_end = 0
    for m in _FIG_REF_RE.finditer(text):
        pieces.append(str(escape(text[last_end : m.start()])))
        img = fig_index.get(int(m.group(1)))
        matched_text = str(escape(m.group(0)))
        if img is None:
            pieces.append(matched_text)
        else:
            caption = _resolve_image_caption(img, fig_caption_index) or ""
            tooltip = f"{caption} — {img.document}, p.{img.page}" if caption else f"{img.document}, p.{img.page}"
            pieces.append(f'<span class="fig-hover" title="{escape(tooltip)}">{matched_text}</span>')
        last_end = m.end()
    pieces.append(str(escape(text[last_end:])))
    return Markup("".join(pieces))


@router.get("/")
def index(request: Request):
    """Pagina della chat, vuota al primo caricamento (storico solo client-side)."""
    # `?v=` sul foglio di stile: una modifica allo stile non resta nascosta dalla cache del browser.
    asset_version = int((STATIC_DIR / "style.css").stat().st_mtime)
    return templates.TemplateResponse(request, "index.html", {"asset_version": asset_version})


_SECTION_LABEL_MAX = 32


def _citation_view(citation: Citation) -> dict:
    """Dati di una citazione per il template, con il titolo di sezione accorciato per il riferimento del passo."""
    title = citation.section_title
    short = title if len(title) <= _SECTION_LABEL_MAX else title[: _SECTION_LABEL_MAX - 1].rstrip() + "…"
    pages = f"{citation.page}-{citation.page_end}" if citation.page_end else str(citation.page)
    pdf_page = citation.page_link.rpartition("#page=")[2]
    return {**citation.model_dump(), "section_short": short, "pages": pages, "pdf_page": pdf_page}


def _decimal(value: float) -> str:
    return f"{value:.2f}".replace(".", ",")


def _fallback_explanation(answer: RagAnswer, settings: Settings) -> str | None:
    """Perché il sistema non ha risposto, in una frase per il pannello "Perché questa risposta?"."""
    if answer.fallback is None or answer.fallback.reason is None:
        return None
    top = answer.retrieved_chunks[0].score if answer.retrieved_chunks else 0.0
    return {
        "no_results": "nessun frammento del manuale corrisponde alla domanda.",
        "disambiguation": (
            "la domanda può riferirsi a operazioni diverse del manuale (o a manuali diversi): rispondere "
            "su quella sbagliata sarebbe peggio che chiedere."
        ),
        "low_confidence": (
            f"il frammento più pertinente ha un punteggio di {_decimal(top)}, sotto la soglia di "
            f"{_decimal(settings.rerank_confidence_threshold)} richiesta per rispondere."
        ),
        "generation_failed": (
            f"il modello non ha prodotto una risposta nel formato richiesto, nemmeno dopo "
            f"{settings.generation_max_retries} nuovi tentativi."
        ),
        "ungrounded": (
            "le risposte generate contenevano tasti, numeri, codici o messaggi assenti dai frammenti citati, "
            f"o indicavano di fare ciò che il manuale vieta, anche dopo {settings.generation_max_retries} "
            "nuovi tentativi. Una risposta non verificata non viene mostrata."
        ),
        "model_fallback": "il modello ha indicato che i frammenti recuperati non rispondono alla domanda.",
    }[answer.fallback.reason]


def _render_answer(request: Request, question: str, answer: RagAnswer, settings: Settings) -> str:
    """Frammento HTML della risposta (`_answer.html`), con il pannello "Perché questa risposta?" già risolto."""
    why_panel = [
        detail_and_score
        for detail_and_score in ((get_chunk_detail(c.chunk_id), c.score) for c in answer.retrieved_chunks)
        if detail_and_score[0] is not None
    ]

    fig_caption_index = _build_fig_caption_index(why_panel)
    images = [(img, _resolve_image_caption(img, fig_caption_index)) for img in answer.images]
    fig_index = _build_fig_index(answer.images)

    blocks = [
        {
            "kind": step.kind,
            "html": _render_instruction_html(step.instruction, fig_index, fig_caption_index),
            "citations": [_citation_view(c) for c in step.citations],
        }
        for step in answer.steps
    ]
    grounding_notes = [
        ("Introduzione" if s.kind == "intro" else "Chiusura" if s.kind == "closing" else f"Passo {s.order}", note)
        for s in answer.steps
        for note in s.grounding_notes
    ]

    return templates.get_template("_answer.html").render(
        {
            "request": request,
            "question": question,
            "answer": answer,
            "intro_blocks": [b for b in blocks if b["kind"] == "intro"],
            "step_blocks": [b for b in blocks if b["kind"] == "step"],
            "closing_blocks": [b for b in blocks if b["kind"] == "closing"],
            "sources": [_citation_view(c) for c in answer.citations],
            "compliance_notes": [
                {"kind": n.kind, "text": n.text, "citation": _citation_view(n.citation) if n.citation else None}
                for n in answer.compliance_notes
            ],
            "fallback_explanation": _fallback_explanation(answer, settings),
            "thresholds": {
                "alta": _decimal(settings.confidence_high_threshold),
                "media": _decimal(settings.confidence_medium_threshold),
            },
            "grounding_notes": grounding_notes,
            "images": images,
            "has_images": bool(images),
            "why_panel": why_panel,
        }
    )


@router.post("/chat", response_class=HTMLResponse)
def chat(request: Request, question: str = Form(...), model_filter: str | None = Form(None)) -> str:
    """Risposta in una volta sola (browser senza JavaScript e test); la pagina usa `POST /chat/stream`."""
    settings = get_settings()
    request_id = str(uuid.uuid4())
    log = logger.bind(request_id=request_id)
    log.info("chat_received", question=question, model_filter=model_filter)
    try:
        with trace(request_id, "chat", route="/chat"):
            answer = answer_query(question, model_filter=model_filter)
    except Exception:
        log.exception("chat_failed")
        raise
    log_answered(log, "chat_answered", answer)
    audit_answer(request_id, question, answer, source="chat")
    return _render_answer(request, question, answer, settings)


def _sse(event: str, data: dict) -> str:
    """Un evento Server-Sent Events: dati su una riga sola (JSON), così i ritorni a capo dell'HTML non lo spezzano."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/chat/stream")
def chat_stream(request: Request, question: str = Form(...), model_filter: str | None = Form(None)) -> StreamingResponse:
    """Come `/chat`, in due fasi: evento `sources` (le pagine scelte, appena il retrieval decide), poi `answer` (l'HTML,
    solo dopo il controllo deterministico) oppure `error`. Il testo non va a token: il JSON grezzo può essere scartato.
    """
    settings = get_settings()
    request_id = str(uuid.uuid4())
    log = logger.bind(request_id=request_id)
    log.info("chat_received", question=question, model_filter=model_filter, stream=True)
    started = time.perf_counter()
    events: queue.Queue[tuple[str, dict] | None] = queue.Queue()

    def on_context(reranked: list) -> None:
        try:
            citations = [_citation_view(c) for c in context_citations(reranked, settings)]
            html = templates.get_template("_sources_preview.html").render({"request": request, "sources": citations})
            events.put(("sources", {"html": html}))
            log.info("chat_sources_sent", sources_seconds=round(time.perf_counter() - started, 3), n_sources=len(citations))
        except Exception:  # le fonti anticipate sono un di più: la risposta non deve dipenderne
            log.exception("chat_sources_failed")

    def work() -> None:
        try:
            with trace(request_id, "chat", route="/chat/stream"):  # il thread non eredita il contesto della richiesta
                answer = answer_query(question, model_filter=model_filter, on_context=on_context)
            log_answered(log, "chat_answered", answer)
            audit_answer(request_id, question, answer, source="chat")
            events.put(("answer", {"html": _render_answer(request, question, answer, settings)}))
        except Exception:
            log.exception("chat_failed")
            events.put(("error", {"message": "Servizio di generazione temporaneamente non disponibile."}))
        finally:
            events.put(None)

    threading.Thread(target=work, name=f"chat-{request_id[:8]}", daemon=True).start()

    def stream() -> Iterator[str]:
        while (item := events.get()) is not None:
            yield _sse(*item)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},  # niente buffer di proxy tra noi e il browser
    )
