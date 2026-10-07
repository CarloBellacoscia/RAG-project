"""Reranking dei candidati recuperati con cross-encoder."""
import math
from functools import lru_cache

from sentence_transformers import CrossEncoder

from app.core.config import Settings, get_settings
from app.core.retrieval.hybrid_retrieval import RetrievedChunk
from app.core.retrieval.query_preprocessing import synonym_terms


@lru_cache
def _get_reranker(model_name: str) -> CrossEncoder:
    return CrossEncoder(model_name, max_length=512)


def get_reranker(settings: Settings | None = None) -> CrossEncoder:
    """Il cross-encoder di reranking (uno per nome di modello)."""
    settings = settings or get_settings()
    return _get_reranker(settings.reranker_model)


def rerank(
    query: str,
    candidates: list[RetrievedChunk],
    top_k: int | None = None,
    settings: Settings | None = None,
) -> list[tuple[RetrievedChunk, float]]:
    """Riordina i candidati con il cross-encoder e ritorna i primi `top_k` con il punteggio in [0, 1].

    I logit passano dal sigmoid per essere confrontabili con le soglie. Se la domanda ha termini equivalenti in
    `synonyms.yaml`, ogni chunk prende il migliore tra il punteggio della domanda e quello della domanda con i sinonimi
    (il cross-encoder non sa che "report Z" è la chiusura fiscale).
    """
    settings = settings or get_settings()
    top_k = top_k if top_k is not None else settings.rerank_top_k
    if not candidates:
        return []

    reranker = get_reranker(settings)
    logits = list(reranker.predict([(query, c.text) for c in candidates]))
    equivalents = synonym_terms(query)
    if equivalents:
        with_synonyms = f"{query} ({', '.join(equivalents)})"
        logits = [max(a, b) for a, b in zip(logits, reranker.predict([(with_synonyms, c.text) for c in candidates]))]
    ranked = sorted(zip(candidates, logits), key=lambda x: x[1], reverse=True)
    return [(chunk, 1 / (1 + math.exp(-float(logit)))) for chunk, logit in ranked[:top_k]]
