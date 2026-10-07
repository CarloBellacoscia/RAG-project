"""Controllo deterministico del grounding: ogni tasto, codice errore, numero e messaggio di un passo deve comparire nei
frammenti che il passo cita o nella domanda. La similarità semantica non distingue un tasto o un numero sbagliato.
"""
import re
from dataclasses import dataclass

_BRACKET_RE = re.compile(r"\[([^\[\]\n]{1,40})\]")
_QUOTED_RE = re.compile(r"[“\"«]([^”\"»\n]{3,60})[”\"»]")
_ERROR_CODE_RE = re.compile(r"\b[A-Z]{1,3}-?\d{2,4}\b")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
# Marcatore di elenco all'inizio del testo ("1. ", "2) "): numerazione, non un dato.
_LEADING_ENUM_RE = re.compile(r"^\s*\d{1,2}[.)]\s+")
# Il manuale scrive le sequenze di tasti cifra per cifra ("1 5 00 REPARTO 1"): per
# riconoscere "15,00" servono anche le concatenazioni di cifre adiacenti.
_DIGIT_RUN_RE = re.compile(r"(?<![\d.,])\d{1,3}(?: \d{1,3}){1,3}(?![\d.,])")
_NUMBER_WORDS = {
    "uno": "1", "una": "1", "due": "2", "tre": "3", "quattro": "4", "cinque": "5",
    "sei": "6", "sette": "7", "otto": "8", "nove": "9", "dieci": "10",
}


@dataclass(frozen=True)
class Entity:
    """Un elemento puntuale citato in un passo della risposta."""

    kind: str  # "tasto" | "codice" | "numero" | "messaggio"
    value: str

    def __str__(self) -> str:
        return f"{self.kind} {self.value}"


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def plain_text(text: str) -> str:
    """Solo lettere e cifre, minuscole, separate da uno spazio: "-STAMPE/AZZER.-" -> "stampe azzer"."""
    return re.sub(r"[\W_]+", " ", text.lower()).strip()


def _number_parts(number: str) -> list[str]:
    """ "15,00" -> ["15", "0"]: parte intera e decimale confrontate separatamente."""
    return [part.lstrip("0") or "0" for part in re.split(r"[.,]", number) if part]


def extract_entities(text: str, key_names: frozenset[str] = frozenset()) -> set[Entity]:
    """Tasti, codici errore, numeri e messaggi tra virgolette del testo.

    `key_names`: nomi di tasto noti, riconosciuti anche senza parentesi quadre se scritti in maiuscolo.
    """
    text = _LEADING_ENUM_RE.sub("", text)
    entities: set[Entity] = set()
    for match in _BRACKET_RE.finditer(text):
        value = _normalize(match.group(1))
        if value and not value.isdigit():  # [1], [4]: cifre digitate, trattate come numeri
            entities.add(Entity("tasto", value))
    for name in key_names:
        if re.search(rf"(?<![\w\[]){re.escape(name)}(?![\w\]])", text):
            entities.add(Entity("tasto", _normalize(name)))
    for match in _ERROR_CODE_RE.finditer(text):
        entities.add(Entity("codice", match.group(0).upper()))
    for match in _NUMBER_RE.finditer(_ERROR_CODE_RE.sub(" ", text)):
        entities.update(Entity("numero", part) for part in _number_parts(match.group(0)))
    for match in _QUOTED_RE.finditer(text):
        entities.add(Entity("messaggio", _normalize(match.group(1))))
    return entities


def _source_numbers(text: str) -> set[str]:
    numbers = {part for match in _NUMBER_RE.finditer(text) for part in _number_parts(match.group(0))}
    for run in _DIGIT_RUN_RE.finditer(text):
        digits = run.group(0).split(" ")
        for start in range(len(digits)):
            for end in range(start + 2, len(digits) + 1):
                numbers.update(_number_parts("".join(digits[start:end])))
                # "1 5 00" -> anche "15,00": l'ultimo gruppo può essere la parte decimale
                if end - start >= 2:
                    numbers.update(_number_parts("".join(digits[start : end - 1])))
    for word in re.findall(r"[a-zàèéìòù]+", text.lower()):
        if word in _NUMBER_WORDS:
            numbers.add(_NUMBER_WORDS[word])
    return numbers


def unsupported_entities(text: str, sources: list[str], key_names: frozenset[str] = frozenset()) -> list[Entity]:
    """Elementi di `text` che non compaiono in nessuna delle `sources` (frammenti citati e domanda)."""
    haystack = _normalize(" ".join(sources))
    plain_haystack = f" {plain_text(' '.join(sources))} "
    numbers = _source_numbers(" ".join(sources))
    missing = []
    for entity in sorted(extract_entities(text, key_names), key=lambda e: (e.kind, e.value)):
        if entity.kind == "numero":
            found = entity.value in numbers
        elif entity.kind == "messaggio":
            # Senza punteggiatura né maiuscole ("--STAMPE/AZZERAM--" e "--STAMPE/AZZERAM.--"): stesse parole, stesso ordine
            found = f" {plain_text(entity.value)} " in plain_haystack
        else:
            found = re.search(rf"(?<!\w){re.escape(entity.value.lower())}(?!\w)", haystack) is not None
        if not found:
            missing.append(entity)
    return missing


def bracketed_key_names(texts: list[str]) -> frozenset[str]:
    """Nomi di tasto scritti tra parentesi quadre in un corpus (es. il manuale indicizzato).

    Solo nomi in maiuscolo di almeno due caratteri non numerici: "[CONTANTI]", "[PREZZO REPARTO]".
    """
    names = set()
    for text in texts:
        for match in _BRACKET_RE.finditer(text):
            name = re.sub(r"\s+", " ", match.group(1)).strip()
            if len(name) >= 2 and name.upper() == name and re.search(r"[A-Z]", name):
                names.add(name)
    return frozenset(names)
