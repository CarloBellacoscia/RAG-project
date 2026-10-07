"""Eventi di log condivisi da `POST /api/query` e `POST /chat`: stessi campi, stessi nomi di evento."""
from __future__ import annotations

from typing import Any

from app.core.config import get_settings
from app.core.generation.schema import RagAnswer


def _seconds(value: float | None) -> float | None:
    return None if value is None else round(value, 3)


def answered_fields(answer: RagAnswer) -> dict[str, Any]:
    """Campi dell'evento `*_answered`: tempi per fase, esito, confidenza e chunk recuperati."""
    timing = answer.timing
    fallback = answer.fallback
    return {
        "retrieval_seconds": _seconds(timing.retrieval_seconds) if timing else None,
        "rerank_seconds": _seconds(timing.rerank_seconds) if timing else None,
        "generation_ttft_seconds": _seconds(timing.generation_ttft_seconds) if timing else None,
        "generation_seconds": _seconds(timing.generation_seconds) if timing else None,
        "e2e_seconds": _seconds(timing.e2e_seconds) if timing else None,
        "n_citations": len(answer.citations),
        "n_retrieved_chunks": len(answer.retrieved_chunks),
        "chunk_ids": [c.chunk_id for c in answer.retrieved_chunks],
        "is_fallback": fallback is not None,
        "fallback_reason": fallback.reason if fallback else None,
        "confidence": answer.confidence,
        "confidence_level": answer.confidence_level,
        "model": get_settings().ollama_model,
    }


def log_answered(log: Any, event: str, answer: RagAnswer) -> None:
    """Registra l'esito di una domanda (`event`: `query_answered` o `chat_answered`)."""
    log.info(event, **answered_fields(answer))
