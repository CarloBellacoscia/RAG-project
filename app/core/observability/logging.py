"""Log strutturato JSON (structlog), correlato da `request_id`: su stdout in UTF-8 e, se configurato, su file con rotazione."""
import logging
import logging.handlers
import os
import sys
from pathlib import Path

import structlog

from app.core.config import get_settings

FILE_LOGGER_NAME = "rag.events"


def _attach_file_handler(path: Path, max_bytes: int, backup_count: int) -> None:
    """Un solo `RotatingFileHandler` sul logger degli eventi, sostituito se cambia il file."""
    file_logger = logging.getLogger(FILE_LOGGER_NAME)
    file_logger.setLevel(logging.INFO)
    file_logger.propagate = False  # non finire anche nell'handler root/uvicorn
    for handler in list(file_logger.handlers):
        file_logger.removeHandler(handler)
        handler.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.handlers.RotatingFileHandler(path, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))
    file_logger.addHandler(handler)


def _write_to_file(_logger, _method: str, event: str) -> str:
    """Ultimo processore: copia nel file la riga JSON già renderizzata."""
    file_logger = logging.getLogger(FILE_LOGGER_NAME)
    if file_logger.handlers:
        file_logger.info(event)
    return event


def configure_logging(log_file: str | Path | None = None, to_stdout: bool = True) -> None:
    """Configura structlog per l'app o per uno script.

    `log_file`: `None` usa `Settings.log_file`, stringa vuota nessun file. `to_stdout=False` scrive solo sul file.
    Richiamabile più volte senza duplicare il file.
    """
    settings = get_settings()
    target = settings.log_file if log_file is None else str(log_file)
    if target:
        _attach_file_handler(Path(target), settings.log_max_bytes, settings.log_backup_count)
    else:
        for handler in list(logging.getLogger(FILE_LOGGER_NAME).handlers):
            logging.getLogger(FILE_LOGGER_NAME).removeHandler(handler)
            handler.close()

    processors: list = [
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.JSONRenderer(ensure_ascii=False),
        _write_to_file,
    ]
    if to_stdout:
        # `reconfigure` e non un nuovo `TextIOWrapper`: distruggendolo si chiuderebbe lo stdout
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        logger_factory = structlog.PrintLoggerFactory(file=sys.stdout)
    else:
        logger_factory = structlog.PrintLoggerFactory(file=_devnull())
    structlog.configure(processors=processors, logger_factory=logger_factory)


_DEVNULL = None


def _devnull():
    global _DEVNULL
    if _DEVNULL is None or _DEVNULL.closed:
        _DEVNULL = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115 - resta aperto per tutta la vita del processo
    return _DEVNULL
