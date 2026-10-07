"""Controllo deterministico di tasti, codici, numeri e messaggi (`app.core.generation.entities`)."""
from app.core.generation.entities import (
    Entity,
    bracketed_key_names,
    extract_entities,
    unsupported_entities,
)

# Estratti reali del manuale PRINT! F (sezioni 6.1 e 4.3).
CHIUSURA = (
    "Per eseguire la chiusura giornaliera e azzerare i dati degli articoli venduti, entrare in\n"
    "modalità Z (3 [CHIAVE]) e premere il tasto [PREZZO REPARTO]\n"
    "A) Premere [CONTANTI].\n"
    "B) Scegliere SI o NO (tasto [REPARTO] o\n"
    "[PREZZO REPARTO] ) e premere [CONTANTI]."
)
QUANTITA = (
    "Per registrare quantità multiple digitare il [X/Ora] dopo aver inserito la quantità da\n"
    "moltiplicare. Es.: 3 articoli da 15,00 € al reparto 1.\nDigitare:\n3 X 1 5 00 REPARTO 1"
)
KEYS = frozenset({"CONTANTI", "PREZZO REPARTO", "REPARTO", "CHIAVE", "SUBTOTALE", "CL"})


def test_correct_step_is_fully_supported() -> None:
    step = "Entra in modalità Z premendo 3 e [CHIAVE], poi premi [PREZZO REPARTO] e conferma con [CONTANTI]."
    assert unsupported_entities(step, [CHIUSURA], KEYS) == []


def test_wrong_key_and_number_are_reported() -> None:
    step = "Entra in modalità X premendo 2 e [CHIAVE], poi premi [SUBTOTALE]."
    missing = unsupported_entities(step, [CHIUSURA], KEYS)
    assert Entity("tasto", "subtotale") in missing
    assert Entity("numero", "2") in missing


def test_key_name_without_brackets_is_checked_only_in_uppercase() -> None:
    assert Entity("tasto", "subtotale") in extract_entities("Premi SUBTOTALE.", KEYS)
    assert extract_entities("Vendi l'articolo sul reparto giusto.", KEYS) == set()


def test_digit_by_digit_key_sequence_supports_the_amount() -> None:
    step = "Digita 3, premi [X/Ora], poi digita 15,00 e premi REPARTO 1."
    assert unsupported_entities(step, [QUANTITA], KEYS) == []


def test_numbers_in_the_question_are_allowed() -> None:
    step = "Inserisci 7,50 e premi [CONTANTI]."
    assert unsupported_entities(step, [CHIUSURA], KEYS) == [Entity("numero", "50"), Entity("numero", "7")]
    assert unsupported_entities(step, [CHIUSURA, "sconto di 7,50 euro"], KEYS) == []


def test_error_codes_and_display_messages() -> None:
    source = 'E30: "DGFE ESAURITO Premere [CL]" Indica che il giornale elettronico (MMC) è esaurito.'
    assert unsupported_entities('L\'errore E30 mostra "DGFE ESAURITO": premi [CL].', [source], KEYS) == []
    missing = unsupported_entities('L\'errore E31 mostra "DGFE PIENO".', [source], KEYS)
    assert missing == [Entity("codice", "E31"), Entity("messaggio", "dgfe pieno")]


def test_number_words_in_source_support_digits() -> None:
    source = "premere due volte il tasto [REPARTO]"
    assert unsupported_entities("Premi 2 volte [REPARTO].", [source], KEYS) == []


def test_leading_enumeration_is_not_a_number() -> None:
    assert extract_entities("1. Premi [CL].", KEYS) == {Entity("tasto", "cl")}


def test_bracketed_key_names_keeps_uppercase_names_only() -> None:
    names = bracketed_key_names([CHIUSURA, QUANTITA, "digitare [1] poi [,] e [ANNULLO SCONTRINO]"])
    assert names == frozenset({"CHIAVE", "PREZZO REPARTO", "CONTANTI", "REPARTO", "ANNULLO SCONTRINO"})


def test_display_message_is_compared_without_punctuation_or_case() -> None:
    # Il manuale ha "--STAMPE/AZZERAM.--" (con il punto), il modello scrive il messaggio senza.
    source = "premere [REPARTO] fino a visualizzare;\n--STAMPE/AZZERAM.--\nDGFE integrale"
    assert unsupported_entities('Visualizza "--STAMPE/AZZERAM--" e "dgfe integrale".', [source], KEYS) == []


def test_display_message_with_different_words_is_still_missing() -> None:
    source = "--STAMPE/AZZERAM.--\nDGFE integrale"
    missing = unsupported_entities('Visualizza "STAMPE/LETTURE".', [source], KEYS)
    assert missing == [Entity("messaggio", "stampe/letture")]
