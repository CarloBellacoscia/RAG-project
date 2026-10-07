"""Domanda di chiarimento quando la domanda può riferirsi a operazioni diverse con lo stesso nome (storno, annullo, reso).

Le operazioni sono in `app/config/documents.yaml` (`operazioni_simili`). Si chiede quale serve quando la domanda
attiva almeno due opzioni, non contiene parole che precisano l'operazione e il primo risultato è una delle opzioni
o ha un punteggio sotto `confidence_medium_threshold`.
"""
from dataclasses import dataclass

from app.core.config import Settings, get_settings
from app.core.ingestion.manifest import get_document_config, in_sections
from app.core.retrieval.hybrid_retrieval import RetrievedChunk
from app.core.retrieval.query_preprocessing import query_words, stem

# Sotto questa lunghezza un attivatore vale solo come parola intera ("reso" non attiva "resoconto")
_MIN_PREFIX_LENGTH = 5


@dataclass
class Clarification:
    """Domanda di chiarimento e domande tra cui scegliere, già formulate per essere rinviate."""

    question: str
    options: list[str]


def _activates(word: str, trigger: str) -> bool:
    return word.startswith(trigger) if len(trigger) >= _MIN_PREFIX_LENGTH else word == trigger


def find_clarification(
    query: str, ranked: list[tuple[RetrievedChunk, float]], settings: Settings | None = None
) -> Clarification | None:
    """La domanda di chiarimento da fare al posto della risposta, o `None` se non serve."""
    settings = settings or get_settings()
    if not ranked:
        return None
    top_chunk, top_score = ranked[0]
    config = get_document_config(top_chunk.metadata.get("doc_id", ""), settings)
    if config is None:
        return None

    words = query_words(query)
    stems = {stem(w) for w in words}
    for group in config.operazioni_simili:
        if stems & {stem(p) for p in group.precisano}:
            continue
        options = [o for o in group.opzioni if any(_activates(w, t) for w in words for t in o.attivatori)]
        if len(options) < 2:
            continue
        top_is_option = any(in_sections(top_chunk.metadata.get("section_path", ""), o.sezioni) for o in options)
        if not top_is_option and top_score >= settings.confidence_medium_threshold:
            continue
        return Clarification(question=group.chiarimento, options=[o.domanda for o in options])
    return None
