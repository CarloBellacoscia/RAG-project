"""Router per il recupero delle immagini ritagliate dai manuali."""
import mimetypes
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from app.core.config import get_settings

router = APIRouter(prefix="/images", tags=["images"])


@router.get("/{image_id}")
def get_image(image_id: str) -> FileResponse:
    """Ritorna l'immagine `{image_id}.{ext}` da `images_dir` (400 se l'id prova a uscire dalla cartella)."""
    if "/" in image_id or "\\" in image_id or ".." in image_id:
        raise HTTPException(status_code=400, detail="image_id non valido")

    images_dir = Path(get_settings().images_dir)
    matches = sorted(images_dir.glob(f"{image_id}.*"))
    if not matches:
        raise HTTPException(status_code=404, detail="Immagine non trovata")

    path = matches[0]
    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return FileResponse(path, media_type=media_type)
