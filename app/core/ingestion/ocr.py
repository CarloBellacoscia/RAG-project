"""OCR per pagine scannerizzate tramite Tesseract (lang='ita')."""
from dataclasses import dataclass
from pathlib import Path

import pytesseract
from pdf2image import convert_from_path

from app.core.config import Settings, get_settings


@dataclass
class OcrResult:
    """Testo estratto via OCR con la relativa confidenza media."""

    text: str
    avg_confidence: float
    low_confidence: bool


def _configure_pytesseract(settings: Settings) -> None:
    if settings.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd


def ocr_page(pdf_path: Path, page_number: int, dpi: int = 300, settings: Settings | None = None) -> OcrResult:
    """Renderizza una pagina del PDF e ne esegue l'OCR con Tesseract."""
    settings = settings or get_settings()
    _configure_pytesseract(settings)

    convert_kwargs = {"dpi": dpi, "first_page": page_number + 1, "last_page": page_number + 1}
    if settings.poppler_path:
        convert_kwargs["poppler_path"] = settings.poppler_path

    images = convert_from_path(pdf_path, **convert_kwargs)
    image = images[0]

    data = pytesseract.image_to_data(image, lang=settings.ocr_lang, output_type=pytesseract.Output.DICT)
    text = pytesseract.image_to_string(image, lang=settings.ocr_lang)

    confidences = [int(c) for c in data["conf"] if c not in ("-1", -1)]
    avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

    return OcrResult(
        text=text,
        avg_confidence=avg_confidence,
        low_confidence=avg_confidence < settings.ocr_confidence_threshold,
    )
