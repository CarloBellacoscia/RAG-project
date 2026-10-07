"""Preprocessing della domanda: parole, radici, sinonimi di `synonyms.yaml`, codici errore, messaggi in maiuscolo.

I sinonimi si confrontano parola per parola o per radice, mai per somiglianza ("reso" non deve attivare "resto").
"""
import re
from functools import lru_cache
from pathlib import Path

import yaml

from app.core.ingestion.metadata import ChunkType

SYNONYMS_PATH = Path(__file__).with_name("synonyms.yaml")

_WORD_RE = re.compile(r"[a-zà-ù0-9]+")
_VOWELS = "aeiouàèéìòù"

# Codici errore come li riconosce il chunker: 1-3 maiuscole (o una minuscola), trattino facoltativo, 2-4 cifre
_ERROR_CODE_RE = re.compile(r"\b(?:[A-Z]{1,3}|[a-z])-?\d{2,4}\b")

# Parole chiave per il boost per tipo (`infer_relevant_types`)
_TYPE_KEYWORDS: dict[ChunkType, tuple[str, ...]] = {
    ChunkType.CONFIGURATION: (
        "impostare",
        "impostazione",
        "impostazioni",
        "configurare",
        "configurazione",
        "configurazioni",
        "wifi",
        "rete",
        "collegare",
        "collegamento",
    ),
    ChunkType.GLOSSARY: (
        "cos'è",
        "cosa significa",
        "cosa vuol dire",
        "che cos'è",
        "definizione",
        "significato",
    ),
    ChunkType.COMPLIANCE: (
        "conformità",
        "conformita",
        "fiscal",
        "lotteria",
        "normativa",
        "supervisore",
        "scontrino fiscale",
    ),
}

_DEFAULT_RELEVANT_TYPES = {ChunkType.PROCEDURE, ChunkType.GENERAL}


@lru_cache
def load_synonym_groups(path: str = str(SYNONYMS_PATH)) -> tuple[tuple[str, ...], ...]:
    """Gruppi di termini equivalenti da `synonyms.yaml`, in minuscolo."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return tuple(tuple(term.lower() for term in group) for group in data.get("equivalenti", []))


def stem(word: str) -> str:
    """Radice grezza per singolare/plurale: toglie la vocale finale alle parole di 5+ lettere."""
    return word[:-1] if len(word) > 4 and word[-1] in _VOWELS else word


def query_words(text: str) -> list[str]:
    """Parole della domanda in minuscolo, senza punteggiatura ("l'ultimo" -> "l", "ultimo")."""
    return _WORD_RE.findall(text.lower())


def _stems(text: str) -> list[str]:
    return [stem(w) for w in query_words(text)]


def _contains(words: list[str], phrase: list[str]) -> bool:
    n = len(phrase)
    return n > 0 and any(words[i : i + n] == phrase for i in range(len(words) - n + 1))


def synonym_terms(query: str, groups: tuple[tuple[str, ...], ...] | None = None) -> list[str]:
    """Gli altri termini dei gruppi di sinonimi citati dalla domanda (parola per parola o per radice), esclusi quelli già presenti."""
    groups = groups if groups is not None else load_synonym_groups()
    words = _stems(query)
    extra: list[str] = []
    for group in groups:
        if not any(_contains(words, _stems(term)) for term in group):
            continue
        extra.extend(t for t in group if not _contains(words, _stems(t)) and t not in extra)
    return extra


def expand_query(query: str, groups: tuple[tuple[str, ...], ...] | None = None) -> str:
    """La domanda intatta, seguita dai termini equivalenti (`synonym_terms`)."""
    extra = synonym_terms(query, groups)
    return f"{query} {' '.join(extra)}" if extra else query


def strip_error_codes(query: str) -> str:
    """La domanda senza codici errore ("Ho l'errore C12 carta esaurita" -> "Ho l'errore carta esaurita")."""
    return " ".join(_ERROR_CODE_RE.sub(" ", query).split())


_UPPERCASE_WORD_RE = re.compile(r"\b[A-ZÀ-Ü]{2,}\b")


def uppercase_phrases(query: str) -> list[str]:
    """Sequenze di almeno due parole in maiuscolo ("TESTINA SOLLEVATA"), esclusi codici errore e cifre: i messaggi del display."""
    phrases: list[str] = []
    current: list[str] = []
    for token in re.findall(r"[\w'’]+", query):
        if _UPPERCASE_WORD_RE.fullmatch(token) and not _ERROR_CODE_RE.fullmatch(token):
            current.append(token)
        else:
            if len(current) >= 2:
                phrases.append(" ".join(current))
            current = []
    if len(current) >= 2:
        phrases.append(" ".join(current))
    return phrases


def extract_error_code(query: str) -> str | None:
    """Estrae un codice errore dalla query ("E60", "C12", "e-60" -> "E60"), se presente."""
    match = _ERROR_CODE_RE.search(query)
    return match.group(0).upper().replace("-", "") if match else None


def infer_relevant_types(query: str) -> set[ChunkType]:
    """Tipi di chunk da favorire nel retrieval (boost, mai filtro): procedure e sezioni generali più quelli suggeriti da parole chiave."""
    types = set(_DEFAULT_RELEVANT_TYPES)
    if extract_error_code(query):
        types.add(ChunkType.ERROR_CODE)
    lowered = query.lower()
    types.update(chunk_type for chunk_type, keywords in _TYPE_KEYWORDS.items() if any(kw in lowered for kw in keywords))
    return types
