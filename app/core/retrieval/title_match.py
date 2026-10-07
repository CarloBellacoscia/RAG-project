"""Parole rare della domanda presenti nel titolo della sezione prima classificata.

Segnale per rispondere anche con un punteggio di rerank basso: "Come si toglie la batteria interna?" e
"11.1 RIMOZIONE DELLA BATTERIA INTERNA". Rara = nei titoli di al più `max_titles` sezioni ("batteria" sì, "stampa" no).
"""
import os
import re

from app.core.retrieval.query_preprocessing import query_words, stem

_STOPWORDS = frozenset(
    "come cosa che chi dove quando quale quali quanto quanti perché perche posso può puo devo dovrei faccio fare fai "
    "fa si mi ti ci ho hai ha il lo la le gli un uno una di del dello della dei degli delle da dal dalla dai dalle "
    "in nel nella nei nelle su sul sulla sui sulle per con tra fra non più piu poi ora già gia anche sono sia essere "
    "questo questa quello quella mio mia suo sua vorrei voglio vuole vedere sapere errore qual".split()
)
_MIN_COMMON_PREFIX = 6


def content_stems(text: str) -> set[str]:
    """Radici delle parole significative: almeno 3 lettere, non funzionali, non numeri."""
    return {stem(w) for w in query_words(text) if len(w) >= 3 and w not in _STOPWORDS and not w.isdigit()}


def _title_stems(section_path: str) -> set[str]:
    return content_stems(re.sub(r"^\s*\d+(?:\.\d+)*\s+", "", section_path))


def _same_word(a: str, b: str) -> bool:
    return a == b or len(os.path.commonprefix([a, b])) >= _MIN_COMMON_PREFIX


def matching_terms(query_text: str, section_path: str, all_section_paths: list[str], max_titles: int = 4) -> list[str]:
    """Radici rare della domanda presenti nel titolo di `section_path` (vuoto se nessuna)."""
    title = _title_stems(section_path)
    distinct_titles = {p: _title_stems(p) for p in dict.fromkeys(all_section_paths)}
    matches = []
    for word in sorted(content_stems(query_text)):
        if not any(_same_word(word, t) for t in title):
            continue
        titles_with_word = sum(any(_same_word(word, t) for t in stems) for stems in distinct_titles.values())
        if titles_with_word <= max_titles:
            matches.append(word)
    return matches
