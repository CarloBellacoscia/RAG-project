"""Ping periodico che tiene caldo il modello in Ollama (senza Ollama vero)."""
import asyncio

import pytest

from app.core.observability import warmup


def _run(coro):
    return asyncio.run(coro)


def test_keepalive_calls_the_model_every_interval(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    monkeypatch.setattr(warmup, "_load_llm", lambda: calls.append(1) or 0.01)

    async def scenario() -> None:
        async with warmup.llm_keepalive_task(0.02):
            await asyncio.sleep(0.15)

    _run(scenario())
    assert len(calls) >= 2


def test_keepalive_survives_ollama_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def flaky() -> float:
        calls.append(1)
        if len(calls) == 1:
            raise ConnectionError("ollama spento")
        return 0.01

    monkeypatch.setattr(warmup, "_load_llm", flaky)

    async def scenario() -> None:
        async with warmup.llm_keepalive_task(0.02):
            await asyncio.sleep(0.15)

    _run(scenario())
    assert len(calls) >= 2  # dopo l'errore riprova


def test_keepalive_disabled_with_zero_interval(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    monkeypatch.setattr(warmup, "_load_llm", lambda: calls.append(1) or 0.01)

    async def scenario() -> None:
        async with warmup.llm_keepalive_task(0):
            await asyncio.sleep(0.05)

    _run(scenario())
    assert calls == []


def test_keepalive_task_is_cancelled_on_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    monkeypatch.setattr(warmup, "_load_llm", lambda: calls.append(1) or 0.01)

    async def scenario() -> int:
        async with warmup.llm_keepalive_task(0.02):
            await asyncio.sleep(0.05)
        done = len(calls)
        await asyncio.sleep(0.1)
        return done

    done = _run(scenario())
    assert len(calls) == done  # nessun ping dopo la chiusura
