"""Prompt e schemi JSON dei due giudici (`scripts/judge.py`): grounding e risposta attesa, due punteggi 0-2.

Una chiamata per giudizio; in ogni schema liste e motivazione vengono prima del punteggio, così il modello ragiona prima
di votare. `JUDGE_VERSION` va alzato a ogni modifica di prompt o schemi: i file `.judge-*.json` si confrontano solo a
parità di versione.

Storia: v6 punteggi dati dal giudice in un giudizio unico; v7 risposta attesa discorsiva; v8 lo 0 solo per una risposta
sbagliata (un'omissione vale 1); v9 un esempio del manuale riportato con le azioni giuste non è un errore.
"""
from __future__ import annotations

from typing import Any

JUDGE_VERSION = "9"
SCORES = (0, 1, 2)

# --- Giudice 1: fedeltà ai frammenti -----------------------------------------------------------

GROUNDING_SYSTEM = """Valuti la risposta di un assistente che aiuta gli operatori di negozio con il manuale del \
registratore di cassa. Ricevi la DOMANDA, i FRAMMENTI del manuale che l'assistente aveva a disposizione e la RISPOSTA.

Non conosci la risposta giusta e non devi cercarla: valuti solo se quello che la risposta dice è scritto nei frammenti. \
Parafrasi e riordino vanno bene. Contano tasti, numeri, codici, messaggi del display e il senso delle istruzioni (per \
esempio, passi che il frammento dà in sequenza non possono diventare alternative). Ciò che non è nei frammenti non conta \
come sostenuto, anche se è plausibile. Qui non conta se la risposta è completa: una risposta che omette qualcosa ma dice \
solo cose scritte nei frammenti vale 2 (la completezza si valuta a parte).

Rispondi con:
- "non_sostenute": le affermazioni della risposta che non si trovano nei frammenti o li contraddicono (lista vuota se nessuna);
- "motivazione": una o due frasi;
- "punteggio": 2 se tutto è sostenuto dai frammenti; 1 se il contenuto principale è nei frammenti ma qualche dettaglio non \
lo è o è leggermente alterato; 0 se una parte importante è inventata o contraddice i frammenti.

Rispondi in italiano e solo con il JSON richiesto."""

GROUNDING_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "non_sostenute": {"type": "array", "items": {"type": "string"}},
        "motivazione": {"type": "string"},
        "punteggio": {"type": "integer", "enum": list(SCORES)},
    },
    "required": ["non_sostenute", "motivazione", "punteggio"],
}

# --- Giudice 2: fedeltà alla risposta attesa ---------------------------------------------------

TRUTH_SYSTEM = """Confronti la RISPOSTA di un assistente con la RISPOSTA ATTESA, scritta da un esperto leggendo il \
manuale del registratore di cassa. Le due risposte hanno la stessa forma: per una procedura, passi numerati e qualche \
avvertenza; per una domanda informativa, solo testo. A volte c'è anche un elenco di cose che la risposta non deve dire.

Chiediti se un operatore che legge la risposta dell'assistente otterrebbe lo stesso risultato e saprebbe le stesse cose \
importanti di chi legge la risposta attesa. Conta il contenuto, non le parole né il numero di passi: due passi uniti in uno, \
o detti con parole diverse, vanno bene. Un passo necessario manca se non c'è, se usa un tasto diverso o se cambia l'ordine \
della sequenza. Dettagli in più presi dal manuale (esempi, messaggi del display) non sono errori se non cambiano la \
procedura; omettere un dettaglio descrittivo (un esempio, cosa mostra il display o lo scontrino) non è grave. \
Un esempio del manuale (importi, tasti o reparti d'esempio, una sequenza registrata come dimostrazione) che la risposta \
porta insieme alle azioni richieste non è un errore, nemmeno se la risposta attesa non lo riporta: confronta le azioni \
della procedura e ignora l'esempio. Non è un errore neanche una risposta che spiega la procedura solo attraverso \
l'esempio del manuale, se da esso si ricavano le stesse azioni nello stesso ordine. Lo è soltanto un esempio presentato \
come passo obbligatorio che cambia l'esito (per esempio un tasto diverso da quello atteso). Se le note dicono che due \
valori sono entrambi accettabili, accettali.

Rispondi con:
- "mancanti": i passi necessari o le informazioni importanti della risposta attesa che la risposta non riporta o riporta \
in modo sbagliato (lista vuota se nessuno);
- "errori": ciò che la risposta dice e che contraddice la risposta attesa o è tra le cose da non dire (lista vuota se nessuno);
- "motivazione": una o due frasi;
- "punteggio": 2 se l'operatore, seguendo la risposta, porta a termine l'operazione o ha l'informazione chiesta (possono \
mancare dettagli secondari); 1 se la risposta va nella direzione giusta ma è incompleta (manca un passo necessario o \
un'avvertenza importante, o rimanda a un'altra procedura senza spiegarla) o ha un'imprecisione; 0 solo se è sbagliata: \
risponde a un'altra domanda, indica tasti, modalità o procedure diverse da quelle attese, contraddice la risposta attesa, \
dice una cosa da non dire, oppure non dà nessuna delle informazioni chieste. Un'omissione, da sola, vale 1 e non 0.

Rispondi in italiano e solo con il JSON richiesto."""

TRUTH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "mancanti": {"type": "array", "items": {"type": "string"}},
        "errori": {"type": "array", "items": {"type": "string"}},
        "motivazione": {"type": "string"},
        "punteggio": {"type": "integer", "enum": list(SCORES)},
    },
    "required": ["mancanti", "errori", "motivazione", "punteggio"],
}

BLOCK_LABELS = {"intro": "introduzione", "closing": "chiusura", "avvertenza": "avvertenza"}


def block_label(block: dict[str, Any]) -> str:
    """Etichetta leggibile di un blocco della risposta (`intro`, `step` n, `closing`)."""
    kind = block.get("tipo", "step")
    return BLOCK_LABELS.get(kind) or f"passo {block.get('n', '?')}"


def format_answer(blocks: list[dict[str, Any]]) -> str:
    """La risposta come blocchi numerati B1..Bn, senza le fonti citate (il giudice non ne è influenzato)."""
    return "\n".join(f"B{i} ({block_label(b)}): {b['testo']}" for i, b in enumerate(blocks, start=1))


def format_context(chunks: list[dict[str, Any]]) -> str:
    """I frammenti ricevuti dall'assistente, con le stesse etichette S1..Sn del suo prompt."""
    parts = []
    for chunk in chunks:
        pages = str(chunk["pagina_da"]) if chunk["pagina_da"] == chunk["pagina_a"] else f"{chunk['pagina_da']}-{chunk['pagina_a']}"
        parts.append(f"[{chunk['id']}] sezione: {chunk['sezione']} (p.{pages})\n{chunk['testo']}")
    return "\n\n".join(parts)


def format_expected(expected: dict[str, Any], note: str | None = None) -> str:
    """La risposta attesa così com'è scritta, poi le cose da non dire e le note, se presenti."""
    parts = [expected["risposta"].strip()]
    if expected.get("non_deve"):
        parts.append("Da non dire:\n" + "\n".join(f"- {n}" for n in expected["non_deve"]))
    if note:
        parts.append(f"Note: {note}")
    return "\n\n".join(parts)


def grounding_user_prompt(result: dict[str, Any]) -> str:
    return (
        f"DOMANDA: {result['domanda']}\n\n"
        f"FRAMMENTI DEL MANUALE:\n{format_context(result['contesto_chunk'])}\n\n"
        f"RISPOSTA DELL'ASSISTENTE:\n{format_answer(result['passi'])}"
    )


def truth_user_prompt(result: dict[str, Any], expected: dict[str, Any], note: str | None = None) -> str:
    return (
        f"DOMANDA: {result['domanda']}\n\n"
        f"RISPOSTA ATTESA:\n{format_expected(expected, note)}\n\n"
        f"RISPOSTA DELL'ASSISTENTE:\n{format_answer(result['passi'])}"
    )
