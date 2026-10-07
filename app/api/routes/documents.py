"""Route dei manuali: elenco, PDF intero e singole pagine come PNG (con riquadri evidenziati) per il pannello della chat."""
import math
from functools import lru_cache
from typing import Annotated

import fitz  # PyMuPDF
from fastapi import APIRouter, HTTPException, Query, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.core.ingestion.db import get_document_file
from app.core.retrieval.document_scope import list_documents

router = APIRouter(prefix="/documents", tags=["documents"])

# Leggibile a larghezza piena senza pesare (A4 a 130 dpi: ~1000x1400 px)
PAGE_RENDER_DPI = 130
PAGE_CACHE_SIZE = 48


Box = tuple[float, float, float, float]

MAX_BOXES = 8
HIGHLIGHT_COLOR = (0.88, 0.1, 0.1)  # rosso: si distingue dal testo nero e dai disegni del manuale
HIGHLIGHT_WIDTH = 2.5  # punti PDF


def parse_boxes(raw: list[str]) -> tuple[Box, ...]:
    """Riquadri `x0,y0,x1,y1` (punti PDF della pagina) dalla query string; `ValueError` se non validi."""
    if len(raw) > MAX_BOXES:
        raise ValueError("troppi riquadri")
    boxes: list[Box] = []
    for item in raw:
        parts = item.split(",")
        if len(parts) != 4:
            raise ValueError("un riquadro ha quattro coordinate")
        x0, y0, x1, y1 = (float(p) for p in parts)  # ValueError se non numerico
        if not all(math.isfinite(v) for v in (x0, y0, x1, y1)) or x1 <= x0 or y1 <= y0:
            raise ValueError("riquadro non valido")
        boxes.append((x0, y0, x1, y1))
    return tuple(boxes)


@lru_cache(maxsize=PAGE_CACHE_SIZE)
def _render_page(path: str, mtime_ns: int, index: int, dpi: int, boxes: tuple[Box, ...] = ()) -> bytes:
    """PNG della pagina `index` (da 0), con i `boxes` disegnati sulla copia in memoria; `mtime_ns` invalida la cache."""
    with fitz.open(path) as doc:
        page = doc[index]  # IndexError se la pagina non esiste
        for x0, y0, x1, y1 in boxes:
            rect = fitz.Rect(x0, y0, x1, y1) & page.rect  # fuori pagina: si ritaglia
            if not rect.is_empty:
                page.draw_rect(rect, color=HIGHLIGHT_COLOR, width=HIGHLIGHT_WIDTH, overlay=True)
        zoom = dpi / 72
        return page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False).tobytes("png")


class DocumentSummary(BaseModel):
    """Un manuale indicizzato (versione più recente), per scegliere il filtro modello."""

    doc_id: str
    file_name: str
    doc_version: str
    ingested_at: str
    edizione: str | None = None
    modelli: list[str] = []
    pdf_url: str


@router.get("", response_model=list[DocumentSummary])
def get_documents() -> list[DocumentSummary]:
    """Elenco dei manuali indicizzati: `model_filter` di `POST /api/query` accetta `doc_id` o uno dei `modelli`."""
    return [
        DocumentSummary(**vars(d), pdf_url=f"/api/documents/{d.doc_id}")
        for d in list_documents()
    ]


@router.get("/{doc_id}")
def get_document(doc_id: str) -> FileResponse:
    """Il PDF dell'ultima versione indicizzata; il percorso viene dalla tabella `documents`, mai dalla richiesta."""
    document = get_document_file(doc_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Documento non indicizzato")
    if not document.source_path.is_file():
        raise HTTPException(status_code=404, detail="File del documento non trovato")
    return FileResponse(
        document.source_path,
        media_type="application/pdf",
        filename=document.file_name,
        content_disposition_type="inline",
    )


@router.get("/{doc_id}/pages/{page}")
def get_document_page(doc_id: str, page: int, box: Annotated[list[str] | None, Query()] = None) -> Response:
    """Una pagina come PNG. `page` usa la numerazione del visualizzatore (da 1); `box=x0,y0,x1,y1` (ripetibile, punti
    PDF) disegna un riquadro, per mostrare dove sta un'immagine.
    """
    try:
        boxes = parse_boxes(box or [])
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Parametro box non valido: {exc}") from None
    document = get_document_file(doc_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Documento non indicizzato")
    if not document.source_path.is_file():
        raise HTTPException(status_code=404, detail="File del documento non trovato")
    if page < 1:
        raise HTTPException(status_code=404, detail="Pagina inesistente")
    try:
        png = _render_page(
            str(document.source_path), document.source_path.stat().st_mtime_ns, page - 1, PAGE_RENDER_DPI, boxes
        )
    except IndexError:
        raise HTTPException(status_code=404, detail="Pagina inesistente") from None
    except (RuntimeError, ValueError):  # PDF corrotto o non leggibile da PyMuPDF
        raise HTTPException(status_code=404, detail="Documento non leggibile") from None
    return Response(content=png, media_type="image/png", headers={"Cache-Control": "private, max-age=600"})
