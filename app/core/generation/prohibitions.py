"""Controllo deterministico dei divieti: un blocco non deve indicare di fare ciò che il frammento citato vieta.

Si considerano solo i divieti all'imperativo e senza condizioni ("Non modificare la DATA"): "Non" a inizio frase, riga
o voce di elenco, verbo all'infinito e oggetto, senza "se", "durante", "quando"... Un divieto con condizione non vieta
l'azione in sé. Il blocco lo viola se contiene il verbo (o un sinonimo) non negato con quell'oggetto.
"""
import re
from dataclasses import dataclass

_PROHIBITION_RE = re.compile(
    r"(?:^|(?<=[.;:(•\n-]))\s*non\s+(?P<verb>[a-zà-ù]+(?:are|ere|ire))\b(?P<rest>[^.;()•]*)(?P<tail>[^.•]*\.?)",
    re.IGNORECASE,
)
_CONDITION_WORDS = {"se", "durante", "quando", "prima", "fino", "mentre", "finché", "finche", "salvo", "tranne"}
_FILLER_WORDS = {
    "il", "lo", "la", "i", "gli", "le", "l", "un", "una", "uno", "di", "da", "a", "al", "allo", "alla",
    "ai", "agli", "alle", "all", "del", "dello", "della", "dei", "degli", "delle", "dell",
}
_NEGATIONS = {"non", "mai", "evita", "evitare", "evitate", "senza", "vietato", "vietata", "né"}
# Radici di verbi con lo stesso significato nelle istruzioni di un manuale.
_SYNONYM_STEMS = {
    "modifi": ("cambi", "vari", "corregg", "impost"),
    "rimuov": ("togli", "estra"),
    "togli": ("rimuov", "estra"),
}
_WORD_RE = re.compile(r"[a-zà-ù0-9]+")
_CLAUSE_SPLIT_RE = re.compile(r"[.;:!?\n]")


@dataclass(frozen=True)
class Prohibition:
    """Un divieto: la proposizione (`text`), la frase intera da riportare al modello (`sentence`), verbo e oggetto."""

    text: str
    sentence: str
    verb_stems: tuple[str, ...]
    object_word: str


def _stem(verb: str) -> str:
    """Radice dell'infinito: "modificare" -> "modifi" (vale anche per "modifichi"), "rimuovere" -> "rimuov"."""
    stem = verb.lower()[:-3]
    return stem[:-1] if stem.endswith(("c", "g")) else stem


def find_prohibitions(text: str) -> list[Prohibition]:
    """Divieti all'imperativo e senza condizioni presenti in `text`."""
    prohibitions = []
    for match in _PROHIBITION_RE.finditer(text):
        words = _WORD_RE.findall(match.group("rest").lower())
        if not words or _CONDITION_WORDS.intersection(words):
            continue
        object_word = next((w for w in words if w not in _FILLER_WORDS), None)
        if object_word is None:
            continue
        stem = _stem(match.group("verb"))
        clause = " ".join((match.group(0)[: match.start("tail") - match.start()]).split())
        sentence = " ".join(match.group(0).split())
        prohibitions.append(Prohibition(clause, sentence, (stem, *_SYNONYM_STEMS.get(stem, ())), object_word))
    return prohibitions


def violates(text: str, prohibition: Prohibition) -> bool:
    """Vero se `text` indica l'azione vietata: verbo non negato nelle tre parole prima e oggetto del divieto come
    complemento diretto ("modificare la data", "modificare ora e data").
    """
    for clause in _CLAUSE_SPLIT_RE.split(text.lower()):
        words = _WORD_RE.findall(clause)
        for i, word in enumerate(words):
            if not word.startswith(prohibition.verb_stems):
                continue
            if _NEGATIONS.intersection(words[max(0, i - 3) : i]):
                continue
            rest = [w for w in words[i + 1 :] if w not in _FILLER_WORDS]
            objects = rest[:1] + (rest[2:3] if len(rest) > 2 and rest[1] in ("e", "o") else [])
            if prohibition.object_word in objects:
                return True
    return False


def violated_prohibitions(text: str, sources: list[str]) -> list[Prohibition]:
    """Divieti dei frammenti `sources` che `text` viola."""
    return [p for source in sources for p in find_prohibitions(source) if violates(text, p)]
