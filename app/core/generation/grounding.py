"""Grounding dopo la generazione: riferimenti a figure e somiglianza semantica passo-frammenti.

La somiglianza (spec §6) è solo un avviso nel pannello "Perché": il controllo bloccante è in `entities`.
"""
import re
from functools import lru_cache

from sentence_transformers import SentenceTransformer, util

from app.core.config import Settings, get_settings
from app.core.retrieval.hybrid_retrieval import RetrievedChunk

# Riferimento a una figura nel testo, es. "(vedi fig.2)", "figura 1".
_FIG_REF_RE = re.compile(r"\bfig(?:ura)?\.?\s*(\d{1,2})\b", re.IGNORECASE)

# "(vedi figura)" senza numero: vale solo se i frammenti citati hanno in tutto una sola immagine
_GENERIC_FIG_MENTION_RE = re.compile(r"\bfig(?:ura)?\b", re.IGNORECASE)

# Didascalie esplicite, spesso concatenate su una riga: "Figura 1 – … Figura 2 – …"
_FIGURA_CAPTION_RE = re.compile(
    r"Figura\s+(\d{1,2})\s*[–—-]\s*(.+?)(?=\s+Figura\s+\d{1,2}\s*[–—-]|$)",
    re.IGNORECASE | re.DOTALL,
)

# Le frasi più corte ("Chiudere il coperchio.") non danno abbastanza segnale
_MIN_WORDS_FOR_SIMILARITY_CHECK = 8

# Il passo si confronta con finestre di righe (circa un periodo), non con il chunk intero
_GROUNDING_WINDOW_LINES = 3


def extract_fig_refs(text: str) -> set[int]:
    """Numeri di figura citati nel testo (es. "(vedi fig.2)" -> {2})."""
    return {int(n) for n in _FIG_REF_RE.findall(text)}


def resolve_fig_image_id(fig_number: int, chunk: RetrievedChunk) -> str | None:
    """Id dell'immagine del chunk la cui didascalia nomina il numero di figura ("Figura N –", poi "fig.N"); mai a caso."""
    for img in chunk.metadata.get("images") or []:
        numbers = {int(n) for n, _ in _FIGURA_CAPTION_RE.findall(img.get("description") or "")}
        if fig_number in numbers:
            return img["image_id"]
    for img in chunk.metadata.get("images") or []:
        match = _FIG_REF_RE.search(img.get("description") or "")
        if match and int(match.group(1)) == fig_number:
            return img["image_id"]
    return None


@lru_cache
def _get_embedder(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def get_embedder(settings: Settings | None = None) -> SentenceTransformer:
    """Embedder per la similarità (stesso modello dell'indicizzazione, in cache)."""
    settings = settings or get_settings()
    return _get_embedder(settings.embedding_model)


def _best_window_similarity(text: str, chunk_text: str, embedder: SentenceTransformer) -> float:
    """Similarità coseno massima tra `text` e le finestre di righe consecutive di `chunk_text`."""
    lines = [line.strip() for line in chunk_text.split("\n") if line.strip()]
    windows = [" ".join(lines[i : i + _GROUNDING_WINDOW_LINES]) for i in range(len(lines))] or [chunk_text]
    embeddings = embedder.encode([text, *windows])
    return float(util.cos_sim(embeddings[0], embeddings[1:])[0].max())


def semantic_similarity_note(
    text: str, cited_chunks: list[RetrievedChunk], settings: Settings | None = None
) -> str | None:
    """Avviso se il testo di un passo somiglia poco a tutti i frammenti che cita, altrimenti `None`."""
    settings = settings or get_settings()
    if len(text.split()) < _MIN_WORDS_FOR_SIMILARITY_CHECK or not cited_chunks:
        return None
    embedder = get_embedder(settings)
    best = max(_best_window_similarity(text, chunk.text, embedder) for chunk in cited_chunks)
    if best >= settings.grounding_min_similarity:
        return None
    return f"bassa somiglianza semantica con le fonti citate ({best:.2f})"
