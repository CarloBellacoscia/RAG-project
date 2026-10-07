"""Retrieval ibrido (ChromaDB denso + BM25 sparso, fusi con RRF) e lookup esatti: codice errore, messaggio del display,
etichetta di figura, voce di glossario.

Il boost per tipo si applica a tutti i candidati fusi, prima del taglio ai primi N.
"""
import json
import pickle
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from rapidfuzz import fuzz, process

from app.core.config import Settings, get_settings
from app.core.ingestion.chunking import ChunkType
from app.core.ingestion.db import get_connection
from app.core.ingestion.indexing import get_chroma_collection, tokenize_it
from app.core.generation.entities import plain_text
from app.core.retrieval.query_preprocessing import (
    _contains,
    _stems,
    expand_query,
    infer_relevant_types,
    strip_error_codes,
    synonym_terms,
    uppercase_phrases,
)
from app.core.retrieval.title_match import matching_terms

_BM25_FILENAME = "bm25_index.pkl"


@dataclass
class RetrievedChunk:
    """Un chunk recuperato, con testo/metadati risolti e punteggio di fusione."""

    chunk_id: str
    text: str
    metadata: dict
    score: float


def deserialize_metadata(raw_metadata: dict) -> dict:
    """Espande `images_json` e `compliance_json` (Chroma accetta solo scalari); assenti o malformati diventano liste vuote."""
    metadata = dict(raw_metadata)
    for raw_key, key in (("images_json", "images"), ("compliance_json", "compliance_notes")):
        raw = metadata.pop(raw_key, None)
        try:
            metadata[key] = json.loads(raw) if raw else []
        except (TypeError, ValueError):
            metadata[key] = []
    return metadata


def _load_bm25(settings: Settings):
    path = Path(settings.chroma_persist_dir).parent / _BM25_FILENAME
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


# Parole più corte non si correggono né fanno da correzione: quasi ogni coppia corta risulta "simile"
_MIN_WORD_LENGTH_FOR_TYPO_CORRECTION = 4
# `fuzz.ratio` e non `WRatio`: il confronto parziale di WRatio premia parole di lunghezza diversa ("inserisco"/"sc" = 90)
_TYPO_SCORE_CUTOFF = 88
# Una parola che compare una volta sola nel corpus è spesso rumore e non entra nel vocabolario
_MIN_VOCAB_FREQUENCY = 2


@lru_cache
def _build_vocabulary(chroma_persist_dir: str) -> frozenset[str]:
    """Parole del corpus indicizzato (dal file BM25) usate per correggere i refusi della domanda."""
    path = Path(chroma_persist_dir).parent / _BM25_FILENAME
    if not path.exists():
        return frozenset()
    with open(path, "rb") as f:
        data = pickle.load(f)
    counts: dict[str, int] = {}
    for text in data["texts"]:
        for token in tokenize_it(text):
            counts[token] = counts.get(token, 0) + 1
    return frozenset(
        word
        for word, count in counts.items()
        if count >= _MIN_VOCAB_FREQUENCY and len(word) >= _MIN_WORD_LENGTH_FOR_TYPO_CORRECTION
    )


def _correct_words(query: str, vocabulary: frozenset[str]) -> str:
    """Corregge le parole della domanda verso il vocabolario; una candidata contenuta nella parola è una troncatura e si scarta
    ("PRINTF" non deve diventare "print").
    """
    if not vocabulary:
        return query

    words = query.split()
    corrected_words = []
    for word in words:
        core = re.sub(r"[^\w àèéìòù]", "", word.lower()).strip()
        if len(core) < _MIN_WORD_LENGTH_FOR_TYPO_CORRECTION or any(ch.isdigit() for ch in core) or core in vocabulary:
            corrected_words.append(word)
            continue
        match = process.extractOne(core, vocabulary, scorer=fuzz.ratio, score_cutoff=_TYPO_SCORE_CUTOFF)
        if match is None or match[0] in core:
            corrected_words.append(word)
            continue
        # La punteggiatura attorno alla parola resta
        leading = re.match(r"^\W*", word).group(0)
        trailing = re.search(r"\W*$", word).group(0)
        corrected_words.append(f"{leading}{match[0]}{trailing}")
    return " ".join(corrected_words)


def typo_corrections(query: str, settings: Settings | None = None) -> list[str]:
    """Possibili correzioni di refusi, usate solo come termini in più per BM25: denso, reranker e modello ricevono la
    domanda originale. Parole già nel vocabolario, corte o con cifre non si toccano.
    """
    settings = settings or get_settings()
    vocabulary = _build_vocabulary(settings.chroma_persist_dir)
    original = query.split()
    corrected = _correct_words(query, vocabulary).split()
    return [new for old, new in zip(original, corrected) if new != old]


def search_query(query: str, settings: Settings | None = None) -> str:
    """Testo usato dalla ricerca BM25: domanda, termini equivalenti e possibili correzioni di refusi."""
    corrections = typo_corrections(query, settings)
    expanded = expand_query(query)
    return f"{expanded} {' '.join(corrections)}" if corrections else expanded


def reciprocal_rank_fusion(
    dense_ids: list[str],
    sparse_ids: list[str],
    k: int = 60,
) -> dict[str, float]:
    """Fonde due liste ordinate di chunk_id con RRF; ritorna i punteggi di tutti i candidati, senza taglio."""
    scores: dict[str, float] = {}
    for rank, chunk_id in enumerate(dense_ids):
        scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)
    for rank, chunk_id in enumerate(sparse_ids):
        scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)
    return scores


def apply_type_boost(
    scores: dict[str, float],
    chunk_types: dict[str, str],
    relevant_types: set[ChunkType],
    boost: float = 1.2,
) -> dict[str, float]:
    """Moltiplica il punteggio RRF dei candidati del tipo atteso; non toglie mai nessun candidato."""
    relevant_values = {t.value for t in relevant_types}
    return {
        chunk_id: (score * boost if chunk_types.get(chunk_id) in relevant_values else score)
        for chunk_id, score in scores.items()
    }


def needs_disambiguation(results: list[RetrievedChunk], margin: float | None = None, settings: Settings | None = None) -> bool:
    """Rileva se i top risultati appartengono a `doc_id` diversi con score comparabile."""
    settings = settings or get_settings()
    margin = margin if margin is not None else settings.disambiguation_margin
    top5 = results[:5]
    if not top5:
        return False

    doc_ids = {r.metadata.get("doc_id") for r in top5}
    if len(doc_ids) <= 1:
        return False

    top_score = top5[0].score
    top_doc_id = top5[0].metadata.get("doc_id")
    competitors = [
        r for r in top5 if r.metadata.get("doc_id") != top_doc_id and r.score >= top_score * (1 - margin)
    ]
    return len(competitors) > 0


def try_direct_lookup(code: str, settings: Settings | None = None) -> RetrievedChunk | None:
    """Chunk associato a un codice errore in `error_lookup`; il chiamante lo unisce ai risultati del retrieval."""
    settings = settings or get_settings()
    conn = get_connection(settings)
    try:
        row = conn.execute("SELECT chunk_id FROM error_lookup WHERE code = ?", (code,)).fetchone()
    finally:
        conn.close()
    if not row:
        return None

    collection = get_chroma_collection(settings)
    got = collection.get(ids=[row[0]], include=["documents", "metadatas"])
    if not got["ids"]:
        return None
    metadata = deserialize_metadata(got["metadatas"][0])
    return RetrievedChunk(chunk_id=got["ids"][0], text=got["documents"][0], metadata=metadata, score=0.0)


def try_message_lookup(query: str, settings: Settings | None = None) -> RetrievedChunk | None:
    """Voce di errore che contiene un messaggio del display scritto in maiuscolo nella domanda, solo se è una sola.

    La corrispondenza esatta è più affidabile del cross-encoder, che valuta poco le voci corte.
    """
    phrases = [plain_text(p) for p in uppercase_phrases(query)]
    if not phrases:
        return None
    settings = settings or get_settings()
    got = get_chroma_collection(settings).get(where={"chunk_type": "error_code"}, include=["documents", "metadatas"])
    for phrase in phrases:
        matches = [
            (chunk_id, text, meta)
            for chunk_id, text, meta in zip(got["ids"], got["documents"], got["metadatas"])
            if f" {phrase} " in f" {plain_text(text)} "
        ]
        if len(matches) == 1:
            chunk_id, text, meta = matches[0]
            return RetrievedChunk(chunk_id=chunk_id, text=text, metadata=deserialize_metadata(meta), score=0.0)
    return None


def match_label_chunk(
    query: str,
    labels_by_chunk: dict[str, list[str]],
    max_labels: int = 1,
    texts_by_chunk: dict[str, str] | None = None,
) -> str | None:
    """Id del chunk la cui figura ha una casella con una parola rara della domanda (anche tramite sinonimi); `None` se non
    è uno solo. Rara = in al più `max_labels` caselle. A pari merito vince il chunk il cui testo contiene le etichette.
    """
    words = f"{strip_error_codes(query)} {' '.join(synonym_terms(query))}"
    all_labels = [label for labels in labels_by_chunk.values() for label in labels]
    scores = {
        chunk_id: sum(len(matching_terms(words, label, all_labels, max_labels)) for label in labels)
        for chunk_id, labels in labels_by_chunk.items()
    }
    best = max(scores.values(), default=0)
    winners = [chunk_id for chunk_id, score in scores.items() if score == best]
    if best > 0 and len(winners) > 1 and texts_by_chunk:
        owned = {c: sum(label in texts_by_chunk.get(c, "") for label in labels_by_chunk[c]) for c in winners}
        top = max(owned.values())
        winners = [c for c in winners if owned[c] == top] if top > 0 else winners
    return winners[0] if best > 0 and len(winners) == 1 else None


def try_label_lookup(query: str, settings: Settings | None = None) -> RetrievedChunk | None:
    """Chunk della figura con la casella nominata dalla domanda ("Spia POWER"): il chiamante lo porta nel contesto
    esente dalla soglia, senza metterlo primo né dargli affidabilità alta.
    """
    settings = settings or get_settings()
    got = get_chroma_collection(settings).get(include=["documents", "metadatas"])
    labels_by_chunk: dict[str, list[str]] = {}
    chunks: dict[str, tuple[str, dict]] = {}
    for chunk_id, text, raw_meta in zip(got["ids"], got["documents"], got["metadatas"]):
        metadata = deserialize_metadata(raw_meta)
        labels = [label for image in metadata.get("images") or [] for label in image.get("labels") or []]
        if labels:
            labels_by_chunk[chunk_id] = labels
            chunks[chunk_id] = (text, metadata)
    chunk_id = match_label_chunk(
        query, labels_by_chunk, settings.label_match_max_labels, {c: text for c, (text, _) in chunks.items()}
    )
    if chunk_id is None:
        return None
    text, metadata = chunks[chunk_id]
    return RetrievedChunk(chunk_id=chunk_id, text=text, metadata=metadata, score=0.0)


_PARENTHESIS_RE = re.compile(r"\([^)]*\)")


def glossary_term(text: str) -> str:
    """Il termine di una voce di glossario ("reparto (merceologico): …" -> "reparto")."""
    return " ".join(_PARENTHESIS_RE.sub(" ", text.split(":", 1)[0]).split()).lower()


def match_glossary_chunk(query: str, terms_by_chunk: dict[str, str], titles: list[str]) -> str | None:
    """Id della voce di glossario il cui termine è nella domanda e in nessun titolo di sezione; `None` se non è una sola.

    Un termine che è anche un titolo ("reso", "storno") ha una sua sezione, che il retrieval trova da sé.
    """
    words = _stems(query)
    title_words = [_stems(title) for title in titles]
    matches = []
    for chunk_id, term in terms_by_chunk.items():
        phrase = _stems(term)
        if not phrase or not _contains(words, phrase):
            continue
        if any(_contains(title, phrase) for title in title_words):
            continue
        matches.append(chunk_id)
    return matches[0] if len(matches) == 1 else None


def try_glossary_lookup(query: str, settings: Settings | None = None) -> RetrievedChunk | None:
    """La voce di glossario nominata dalla domanda, se il manuale ne parla solo lì (`match_glossary_chunk`)."""
    settings = settings or get_settings()
    got = get_chroma_collection(settings).get(include=["documents", "metadatas"])
    glossary: dict[str, tuple[str, dict]] = {}
    titles: list[str] = []
    for chunk_id, text, raw_meta in zip(got["ids"], got["documents"], got["metadatas"]):
        if raw_meta.get("chunk_type") == "glossary":
            glossary[chunk_id] = (text, raw_meta)
        else:
            titles.append(raw_meta.get("section_path", ""))
    chunk_id = match_glossary_chunk(query, {c: glossary_term(text) for c, (text, _) in glossary.items()}, titles)
    if chunk_id is None:
        return None
    text, raw_meta = glossary[chunk_id]
    return RetrievedChunk(chunk_id=chunk_id, text=text, metadata=deserialize_metadata(raw_meta), score=0.0)


def section_paths(settings: Settings | None = None) -> list[str]:
    """Titoli di tutte le sezioni indicizzate (uno per chunk), per `title_match.matching_terms`."""
    got = get_chroma_collection(settings or get_settings()).get(include=["metadatas"])
    return [meta.get("section_path", "") for meta in got["metadatas"]]


def hybrid_retrieve(query: str, top_n: int | None = None, settings: Settings | None = None) -> list[RetrievedChunk]:
    """I `top_n` chunk più pertinenti: ricerca densa e BM25 su tutti i chunk, fusione RRF e boost per tipo."""
    settings = settings or get_settings()
    top_n = top_n if top_n is not None else settings.hybrid_top_n

    expanded = expand_query(query)

    collection = get_chroma_collection(settings)
    # Ricerca densa: domanda e termini equivalenti, senza le correzioni di refusi (solo BM25).
    dense = collection.query(query_texts=[expanded], n_results=settings.dense_top_k)
    dense_ids = dense["ids"][0] if dense["ids"] else []

    bm25_data = _load_bm25(settings)
    sparse_ids: list[str] = []
    if bm25_data is not None:
        tokens = tokenize_it(search_query(query, settings))
        scores = bm25_data["bm25"].get_scores(tokens)
        ranked = sorted(zip(bm25_data["chunk_ids"], scores), key=lambda x: x[1], reverse=True)
        sparse_ids = [chunk_id for chunk_id, score in ranked[: settings.sparse_top_k] if score > 0]

    fused_scores = reciprocal_rank_fusion(dense_ids, sparse_ids, k=settings.rrf_k)
    if not fused_scores:
        return []

    candidate_ids = list(fused_scores.keys())
    got = collection.get(ids=candidate_ids, include=["documents", "metadatas"])
    metadata_by_id = {cid: deserialize_metadata(meta) for cid, meta in zip(got["ids"], got["metadatas"])}
    text_by_id = dict(zip(got["ids"], got["documents"]))
    chunk_types = {cid: meta.get("chunk_type") for cid, meta in metadata_by_id.items()}

    relevant_types = infer_relevant_types(query)
    boosted_scores = apply_type_boost(fused_scores, chunk_types, relevant_types, boost=settings.type_boost_factor)

    top_ids = sorted(boosted_scores, key=boosted_scores.get, reverse=True)[:top_n]
    return [
        RetrievedChunk(chunk_id=cid, text=text_by_id[cid], metadata=metadata_by_id[cid], score=boosted_scores[cid])
        for cid in top_ids
        if cid in metadata_by_id
    ]


def fetch_section_chunks(doc_id: str, section_number: str, settings: Settings | None = None) -> list[RetrievedChunk]:
    """Chunk di `doc_id` della sezione `section_number` o di una sua sottosezione, in ordine di pagina.

    Serve a seguire i rimandi del manuale ("vedi cap. 2.1"). Il numero deve aprire `section_path` o un suo segmento:
    "2.1" non prende "12.1" né "2.10".
    """
    settings = settings or get_settings()
    collection = get_chroma_collection(settings)
    got = collection.get(where={"doc_id": doc_id}, include=["documents", "metadatas"])
    pattern = re.compile(rf"(?:^|[>/|›»·]\s*){re.escape(section_number)}(?:\.\d+)*(?=[\s.:–-]|$)")
    chunks = []
    for chunk_id, text, raw_meta in zip(got["ids"], got["documents"], got["metadatas"]):
        metadata = deserialize_metadata(raw_meta)
        if pattern.search(metadata.get("section_path") or ""):
            chunks.append(RetrievedChunk(chunk_id=chunk_id, text=text, metadata=metadata, score=0.0))
    return sorted(chunks, key=lambda c: (c.metadata.get("page_start") or 0, c.chunk_id))
