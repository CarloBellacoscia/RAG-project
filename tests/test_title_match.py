from app.core.retrieval.title_match import matching_terms

TITOLI = [
    "2.1 SOSTITUZIONE DEL ROTOLO SCONTRINO",
    "2.2 GIORNALE ELETTRONICO",
    "3.7 PROGRAMMAZIONE IVA",
    "3.16 SCORPORO IVA SU SCONTRINO",
    "5.6 LETTURA PERIODICA IVA",
    "3.3 PROGRAMMAZIONE REPARTI",
    "3.4 PROGRAMMAZIONE CLIENTI",
    "3.6 PROGRAMMAZIONE OPERATORI",
    "4.12 STAMPA CODICE FISCALE E STRINGA ALFANUMERICA",
    "4.14 FATTURA INTERNA",
    "11.1 RIMOZIONE DELLA BATTERIA INTERNA",
    "7 LISTA MESSAGGI DI ERRORE",
]


def test_rare_word_in_the_title_matches() -> None:
    assert "batteri" in matching_terms("Come si toglie la batteria interna?", "11.1 RIMOZIONE DELLA BATTERIA INTERNA", TITOLI)


def test_synonym_terms_appended_to_the_query_match() -> None:
    query = "Ho l'errore carta esaurita, cosa faccio? fine carta rotolo esaurito"
    assert matching_terms(query, "2.1 SOSTITUZIONE DEL ROTOLO SCONTRINO", TITOLI) == ["rotol"]


def test_word_in_the_title_of_the_section_but_not_of_the_query_does_not_match() -> None:
    assert matching_terms("Come collego il POS alla cassa?", "2.2 GIORNALE ELETTRONICO", TITOLI) == []


def test_common_words_do_not_match() -> None:
    # "programmazione" è in tre titoli, "stampa" e "codice" in troppi contesti generici.
    assert matching_terms("Come faccio la programmazione?", "3.3 PROGRAMMAZIONE REPARTI", TITOLI, max_titles=2) == []


def test_short_words_like_iva_match_when_they_are_rare_enough() -> None:
    assert matching_terms("Come imposto le aliquote IVA?", "3.7 PROGRAMMAZIONE IVA", TITOLI, max_titles=3) == ["iva"]
    assert matching_terms("Come imposto le aliquote IVA?", "3.7 PROGRAMMAZIONE IVA", TITOLI, max_titles=2) == []


def test_unrelated_query_matches_nothing() -> None:
    assert matching_terms("Quanto costa il pane oggi?", "3.6 PROGRAMMAZIONE OPERATORI", TITOLI) == []


def test_uppercase_phrases_find_display_messages() -> None:
    from app.core.retrieval.query_preprocessing import uppercase_phrases

    assert uppercase_phrases("La cassa mostra il messaggio TESTINA SOLLEVATA") == ["TESTINA SOLLEVATA"]
    assert uppercase_phrases("Il display dice FINE CARTA, cosa faccio? Poi DGFE IN ESAURIMENTO") == ["FINE CARTA", "DGFE IN ESAURIMENTO"]
    # Un solo termine in maiuscolo (DGFE, IVA), un codice errore o una parola in minuscolo in mezzo: nessuna frase.
    assert uppercase_phrases("Come sostituisco il DGFE quando E60 è pieno?") == []
    assert uppercase_phrases("Come imposto le aliquote IVA?") == []
