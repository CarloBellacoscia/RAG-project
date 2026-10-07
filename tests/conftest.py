import os

# Prima di importare `app`: i test non devono creare `logs/` nella cartella del progetto.
os.environ["LOG_FILE"] = ""

import pytest  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.core.generation import rag_pipeline  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_storage(tmp_path, monkeypatch):
    """Database SQLite, indice e immagini in una cartella temporanea: i test non toccano `app/data/`."""
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("IMAGES_DIR", str(tmp_path / "images"))
    get_settings.cache_clear()
    rag_pipeline._document_names.clear()
    yield
    get_settings.cache_clear()
