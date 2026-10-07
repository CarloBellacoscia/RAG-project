"""Tracing minimo: uno span per fase nel log JSON, correlato da `request_id`.

`docs/Challenge.pdf` §4 chiede di poter seguire una richiesta fase per fase. Qui il minimo che lo permette senza
aggiungere un collettore (OpenTelemetry, Phoenix) allo stack leggero: ogni fase della pipeline (retrieval, rerank,
generazione) scrive un evento `span` con lo stesso `request_id` degli eventi `*_received` e `*_answered`, il suo `span_id`,
il `parent_span_id` (la fase che la contiene), la durata e l'esito. Basta `grep` o `jq` su `logs/app.jsonl`:

    jq 'select(.request_id == "…")' logs/app.jsonl

Gli span sono attivi solo dentro `trace()`, aperta dalle route: negli script di valutazione e nei test `span()` non fa nulla.
"""
from __future__ import annotations

import contextvars
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import structlog

logger = structlog.get_logger("rag.trace")

_trace_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("trace_id", default=None)
_parent_span_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("parent_span_id", default=None)


@contextmanager
def trace(request_id: str, name: str = "request", **attributes: Any) -> Iterator[dict[str, Any]]:
    """Apre la traccia di una richiesta: lo span radice `name` contiene gli span delle fasi."""
    token = _trace_id.set(request_id)
    try:
        with span(name, **attributes) as root:
            yield root
    finally:
        _trace_id.reset(token)


@contextmanager
def span(name: str, **attributes: Any) -> Iterator[dict[str, Any]]:
    """Una fase: a fine blocco scrive l'evento `span` (durata, esito, attributi aggiunti nel blocco).

    Il dizionario ceduto raccoglie altri attributi noti solo a fase finita (`fase["ttft_seconds"] = …`). Fuori da una
    `trace()` non scrive nulla. Se il blocco solleva, l'esito è `error` e l'eccezione prosegue.
    """
    request_id = _trace_id.get()
    if request_id is None:
        yield attributes
        return
    span_id = uuid.uuid4().hex[:16]
    token = _parent_span_id.set(span_id)
    parent_span_id = token.old_value if token.old_value is not contextvars.Token.MISSING else None
    started = time.perf_counter()
    status = "ok"
    try:
        yield attributes
    except BaseException:
        status = "error"
        raise
    finally:
        _parent_span_id.reset(token)
        logger.info(
            "span",
            request_id=request_id,
            span=name,
            span_id=span_id,
            parent_span_id=parent_span_id,
            status=status,
            duration_seconds=round(time.perf_counter() - started, 3),
            **attributes,
        )
