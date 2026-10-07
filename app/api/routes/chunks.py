"""Router per l'ispezione dei chunk indicizzati."""
from fastapi import APIRouter, HTTPException

from app.core.config import Settings, get_settings
from app.core.generation.rag_pipeline import (
    image_reference,
    page_link,
    printed_page,
    resolve_document_name,
)
from app.core.generation.schema import ChunkDetail
from app.core.ingestion.indexing import get_chroma_collection
from app.core.retrieval.hybrid_retrieval import deserialize_metadata

router = APIRouter(prefix="/chunks", tags=["chunks"])


def get_chunk_detail(chunk_id: str, settings: Settings | None = None) -> ChunkDetail | None:
    """Dettaglio di un chunk indicizzato, o `None`; usato anche dal pannello "Perché" della chat."""
    settings = settings or get_settings()
    collection = get_chroma_collection(settings)
    got = collection.get(ids=[chunk_id], include=["documents", "metadatas"])
    if not got["ids"]:
        return None

    metadata = deserialize_metadata(got["metadatas"][0])
    doc_id = metadata.get("doc_id", "?")
    document = resolve_document_name(doc_id, settings)
    page_start = printed_page(metadata)
    images = [image_reference(img, doc_id, document) for img in metadata.get("images", [])]
    return ChunkDetail(
        chunk_id=got["ids"][0],
        document=document,
        doc_version=metadata.get("doc_version", "?"),
        chunk_type=metadata.get("chunk_type", "?"),
        section_title=metadata.get("section_path", "?"),
        page_start=page_start,
        page_end=metadata.get("page_label_end") or metadata.get("page_end", 0) + 1,
        page_link=page_link(doc_id, metadata.get("page_start", 0) + 1),
        text=got["documents"][0],
        compliance_warning=metadata.get("compliance_warning") or None,
        ocr_low_confidence=bool(metadata.get("ocr_low_confidence", False)),
        images=images,
    )


@router.get("/{chunk_id}", response_model=ChunkDetail)
def get_chunk(chunk_id: str) -> ChunkDetail:
    """Ritorna il dettaglio di un chunk indicizzato dato il suo id."""
    detail = get_chunk_detail(chunk_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Chunk non trovato")
    return detail
