"""Client LLM del giudice: solo tooling di valutazione in `scripts/`, l'app non lo importa e resta 100% locale.

Due backend con la stessa interfaccia (`name`, `check_available`, `complete_json`): `LocalJudge` (Ollama, default) e
`CloudJudge` (API Claude, SOLO con `--judge cloud`: il testo del manuale e delle risposte esce dalla macchina; serve
`pip install anthropic` e `ANTHROPIC_API_KEY`).
"""
from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass
from typing import Any, Protocol

# Diverso dal generatore per limitare l'auto-preferenza; qwen3.5:9b (6,6 GB) in una GPU da 8 GB finisce in parte su CPU
DEFAULT_LOCAL_JUDGE_MODEL = "qwen2.5:7b-instruct-q4_K_M"
DEFAULT_CLOUD_JUDGE_MODEL = "claude-opus-5-5"
DEFAULT_NUM_CTX = 12288


class JudgeError(RuntimeError):
    """Il giudice non ha prodotto un JSON utilizzabile."""


class Judge(Protocol):
    name: str

    def check_available(self) -> None: ...

    def complete_json(self, system: str, user: str, schema: dict[str, Any], max_tokens: int | None = None) -> dict[str, Any]: ...


@dataclass
class LocalJudge:
    """Giudice locale via Ollama: JSON vincolato dallo schema, temperatura 0, senza ragionamento libero."""

    model: str
    host: str
    num_ctx: int = DEFAULT_NUM_CTX
    timeout_seconds: float = 180.0
    max_attempts: int = 2
    max_output_tokens: int = 3000  # un giudizio sensato è ~1000 token; oltre è una ripetizione

    @classmethod
    def from_settings(cls, settings: Any, model: str | None = None, num_ctx: int | None = None) -> LocalJudge:
        return cls(
            model=model or os.environ.get("JUDGE_MODEL") or DEFAULT_LOCAL_JUDGE_MODEL,
            host=settings.ollama_host,
            num_ctx=num_ctx or DEFAULT_NUM_CTX,
        )

    @property
    def name(self) -> str:
        return f"ollama:{self.model}"

    def check_available(self) -> None:
        import ollama

        try:
            models = {m.model for m in ollama.Client(host=self.host).list().models}
        except Exception as exc:  # noqa: BLE001 - qualunque errore di connessione va spiegato allo stesso modo
            raise JudgeError(f"Ollama non raggiungibile su {self.host} ({exc})") from exc
        if self.model not in models:
            raise JudgeError(f"Modello {self.model} non presente in Ollama: `ollama pull {self.model}`")

    def complete_json(self, system: str, user: str, schema: dict[str, Any], max_tokens: int | None = None) -> dict[str, Any]:
        """Una risposta JSON conforme allo schema; un nuovo tentativo se il JSON non si legge.

        Se il prompt riempie tutto `num_ctx` Ollama lo tronca in silenzio dall'inizio: si rifiuta
        il giudizio invece di valutare un contesto tagliato (alza `--num-ctx`). `max_tokens` abbassa il
        tetto ai token generati per le chiamate brevi (default `max_output_tokens`).
        """
        import ollama

        limit = max_tokens or self.max_output_tokens
        client = ollama.Client(host=self.host, timeout=self.timeout_seconds)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        last_error = ""
        for _ in range(self.max_attempts):
            try:
                response = client.chat(
                    model=self.model,
                    messages=messages,
                    format=schema,
                    # Tetto ai token generati: senza, un elenco lungo può degenerare in una ripetizione senza fine.
                    options={"temperature": 0.0, "num_ctx": self.num_ctx, "num_predict": limit},
                    think=False,
                    keep_alive="10m",
                )
            except Exception as exc:  # noqa: BLE001 - timeout, connessione o errore di Ollama: la corsa deve continuare
                last_error = f"errore di Ollama ({type(exc).__name__}: {exc})"
                continue
            prompt_tokens = response.get("prompt_eval_count") if hasattr(response, "get") else None
            if prompt_tokens is not None and prompt_tokens >= self.num_ctx - 16:
                raise JudgeError(f"prompt troncato ({prompt_tokens} token su num_ctx {self.num_ctx}): alza --num-ctx")
            if response.get("done_reason") == "length":
                last_error = f"risposta interrotta al limite di {limit} token (il giudice non ha chiuso il JSON)"
                continue
            content = response["message"]["content"]
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError as exc:
                last_error = f"JSON non valido ({exc})"
                continue
            if isinstance(parsed, dict):
                return parsed
            last_error = "il JSON non è un oggetto"
        raise JudgeError(f"{self.name}: {last_error}")


def strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Copia dello schema con `additionalProperties: false` su ogni oggetto (richiesto dai structured output Claude)."""
    result = copy.deepcopy(schema)

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object":
                node["additionalProperties"] = False
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for item in node:
                visit(item)

    visit(result)
    return result


@dataclass
class CloudJudge:
    """Giudice cloud (API Claude) con structured output. Nessun fallback su altro modello: cambierebbe il giudice a metà corsa."""

    model: str = DEFAULT_CLOUD_JUDGE_MODEL
    effort: str = "medium"
    max_tokens: int = 16000

    @property
    def name(self) -> str:
        return f"anthropic:{self.model}"

    def _client(self) -> Any:
        try:
            import anthropic
        except ImportError as exc:
            raise JudgeError("Manca l'SDK: `pip install anthropic` (serve solo per --judge cloud)") from exc
        return anthropic.Anthropic()

    def check_available(self) -> None:
        # Il costruttore fallisce senza credenziali (ANTHROPIC_API_KEY o `ant auth login`).
        try:
            self._client()
        except JudgeError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise JudgeError(f"Credenziali Anthropic non disponibili ({exc})") from exc

    def complete_json(self, system: str, user: str, schema: dict[str, Any], max_tokens: int | None = None) -> dict[str, Any]:
        import anthropic

        client = self._client()
        try:
            response = client.messages.create(
                model=self.model,
                # Con il ragionamento adattivo il tetto deve lasciare spazio anche ai token di pensiero.
                max_tokens=max(self.max_tokens, max_tokens or 0),
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": strict_schema(schema)}},
            )
        except anthropic.APIStatusError as exc:
            raise JudgeError(f"{self.name}: errore API {exc.status_code} ({exc.message})") from exc
        except anthropic.APIConnectionError as exc:
            raise JudgeError(f"{self.name}: connessione non riuscita ({exc})") from exc
        if response.stop_reason == "refusal":
            raise JudgeError(f"{self.name}: richiesta rifiutata ({response.stop_details})")
        if response.stop_reason == "max_tokens":
            raise JudgeError(f"{self.name}: risposta troncata a max_tokens={self.max_tokens}")
        text = next((b.text for b in response.content if b.type == "text"), "")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise JudgeError(f"{self.name}: JSON non valido ({exc})") from exc
        if not isinstance(parsed, dict):
            raise JudgeError(f"{self.name}: il JSON non è un oggetto")
        return parsed
