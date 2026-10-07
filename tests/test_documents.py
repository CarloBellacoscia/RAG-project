from pathlib import Path

from fastapi.testclient import TestClient

from app.core.ingestion.db import get_connection, get_document_file, record_ingestion
from app.main import app

client = TestClient(app)


def _register(pdf: Path, version: str = "1", ingested_at: str = "2026-09-27T20:00:00+00:00") -> None:
    conn = get_connection()
    record_ingestion(conn, "printf", version, "hash", ingested_at, pdf)
    conn.close()


def test_document_route_serves_the_registered_pdf_inline(tmp_path: Path) -> None:
    pdf = tmp_path / "printf-manuale.pdf"
    pdf.write_bytes(b"%PDF-1.4 finto")
    _register(pdf)

    response = client.get("/api/documents/printf")

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.headers["content-disposition"].startswith("inline")
    assert response.content == b"%PDF-1.4 finto"


def test_document_route_returns_404_for_unknown_or_missing_documents(tmp_path: Path) -> None:
    assert client.get("/api/documents/sconosciuto").status_code == 404
    _register(tmp_path / "spostato.pdf")
    assert client.get("/api/documents/printf").status_code == 404


def _pdf_with_pages(path: Path, pages: int = 2, label: str = "Pagina di prova") -> Path:
    import fitz

    doc = fitz.open()
    for n in range(1, pages + 1):
        doc.new_page().insert_text((72, 72), f"{label} {n}")
    doc.save(path)
    doc.close()
    return path


def test_page_route_serves_a_png_of_the_requested_page(tmp_path: Path) -> None:
    _register(_pdf_with_pages(tmp_path / "printf-manuale.pdf", pages=3))

    first = client.get("/api/documents/printf/pages/1")
    last = client.get("/api/documents/printf/pages/3")

    assert first.status_code == 200 and last.status_code == 200
    assert first.headers["content-type"] == "image/png"
    assert first.content.startswith(b"\x89PNG") and last.content.startswith(b"\x89PNG")
    assert first.content != last.content  # pagine diverse, immagini diverse
    assert "max-age" in first.headers["cache-control"]


def test_page_route_numbers_pages_like_the_pdf_viewer_link(tmp_path: Path) -> None:
    """`#page=N` è da 1 come nel visualizzatore: la pagina 1 è la prima del PDF, non la seconda."""
    import fitz

    _register(_pdf_with_pages(tmp_path / "printf-manuale.pdf", pages=2))
    expected = fitz.open(tmp_path / "printf-manuale.pdf")[0].get_pixmap(matrix=fitz.Matrix(130 / 72, 130 / 72), alpha=False).tobytes("png")

    assert client.get("/api/documents/printf/pages/1").content == expected


def test_page_route_returns_404_for_missing_pages_and_documents(tmp_path: Path) -> None:
    assert client.get("/api/documents/sconosciuto/pages/1").status_code == 404
    _register(_pdf_with_pages(tmp_path / "printf-manuale.pdf", pages=2))

    assert client.get("/api/documents/printf/pages/3").status_code == 404  # oltre l'ultima
    assert client.get("/api/documents/printf/pages/0").status_code == 404
    assert client.get("/api/documents/printf/pages/-1").status_code == 404
    assert client.get("/api/documents/printf/pages/abc").status_code == 422  # non è un numero


def test_page_route_returns_404_when_the_file_is_gone_or_unreadable(tmp_path: Path) -> None:
    _register(tmp_path / "spostato.pdf")
    assert client.get("/api/documents/printf/pages/1").status_code == 404

    broken = tmp_path / "rotto.pdf"
    broken.write_bytes(b"non un pdf")
    _register(broken, "2", "2026-09-28T10:00:00+00:00")
    assert client.get("/api/documents/printf/pages/1").status_code == 404


def test_page_route_does_not_serve_stale_pages_after_the_pdf_is_replaced(tmp_path: Path) -> None:
    import os

    pdf = _pdf_with_pages(tmp_path / "printf-manuale.pdf", pages=1)
    _register(pdf)
    before = client.get("/api/documents/printf/pages/1").content

    _pdf_with_pages(pdf, pages=1, label="Testo cambiato")  # stesso percorso, contenuto diverso
    os.utime(pdf, ns=(pdf.stat().st_atime_ns, pdf.stat().st_mtime_ns + 5_000_000_000))  # la data cambia

    assert client.get("/api/documents/printf/pages/1").content != before


def test_latest_ingested_version_wins(tmp_path: Path) -> None:
    _register(tmp_path / "v1.pdf", "1", "2026-09-01T10:00:00+00:00")
    _register(tmp_path / "v2.pdf", "2", "2026-09-27T10:00:00+00:00")

    assert get_document_file("printf").file_name == "v2.pdf"


def test_existing_database_gets_the_new_columns(tmp_path: Path, monkeypatch) -> None:
    import sqlite3

    from app.core.config import get_settings

    old_db = tmp_path / "vecchio.db"
    conn = sqlite3.connect(old_db)
    conn.execute(
        "CREATE TABLE documents (doc_id TEXT NOT NULL, doc_version TEXT NOT NULL, content_hash TEXT NOT NULL,"
        " ingested_at TEXT NOT NULL, PRIMARY KEY (doc_id, doc_version))"
    )
    conn.close()
    monkeypatch.setenv("SQLITE_DB_PATH", str(old_db))
    get_settings.cache_clear()

    conn = get_connection()
    columns = {row[1] for row in conn.execute("PRAGMA table_info(documents)")}
    conn.close()

    assert {"file_name", "source_path"} <= columns


def _pixel(png: bytes, x_pt: float, y_pt: float) -> tuple[int, int, int]:
    import fitz

    pix = fitz.Pixmap(png)
    zoom = 130 / 72
    return tuple(pix.pixel(int(x_pt * zoom), int(y_pt * zoom)))[:3]


def test_page_route_draws_the_requested_box(tmp_path: Path) -> None:
    _register(_pdf_with_pages(tmp_path / "printf-manuale.pdf"))

    plain = client.get("/api/documents/printf/pages/1")
    boxed = client.get("/api/documents/printf/pages/1?box=100,200,300,400&box=50,500,90,540")

    assert boxed.status_code == 200 and boxed.content.startswith(b"\x89PNG")
    assert boxed.content != plain.content
    assert _pixel(plain.content, 100, 300) == (255, 255, 255)
    r, g, b = _pixel(boxed.content, 100, 300)  # sul lato sinistro del primo riquadro
    assert r > 200 and g < 80 and b < 80
    r, g, b = _pixel(boxed.content, 70, 500)  # sul lato alto del secondo
    assert r > 200 and g < 80 and b < 80
    assert _pixel(boxed.content, 200, 300) == (255, 255, 255)  # l'interno resta com'è


def test_page_route_clips_boxes_outside_the_page(tmp_path: Path) -> None:
    _register(_pdf_with_pages(tmp_path / "printf-manuale.pdf"))

    assert client.get("/api/documents/printf/pages/1?box=-50,-50,5000,5000").status_code == 200
    assert client.get("/api/documents/printf/pages/1?box=4000,4000,5000,5000").status_code == 200


def test_page_route_rejects_invalid_boxes(tmp_path: Path) -> None:
    _register(_pdf_with_pages(tmp_path / "printf-manuale.pdf"))
    for bad in ("1,2,3", "a,b,c,d", "10,10,5,50", "10,10,50,5", "nan,0,10,10", "inf,0,10,10"):
        assert client.get(f"/api/documents/printf/pages/1?box={bad}").status_code == 422, bad
    too_many = "&".join("box=0,0,10,10" for _ in range(9))
    assert client.get(f"/api/documents/printf/pages/1?{too_many}").status_code == 422


def test_image_reference_links_to_the_viewer_page_with_the_bbox() -> None:
    from app.core.generation.rag_pipeline import image_reference

    ref = image_reference(
        {"image_id": "i1", "page": 13, "page_label": 13, "bbox": [10, 20, 110, 220], "description": "d"},
        "printf",
        "printf-manuale.pdf",
    )

    assert ref.page == 13  # stampata
    assert ref.page_link == "/api/documents/printf#page=14"  # visualizzatore
    assert ref.bbox == (10, 20, 110, 220)
