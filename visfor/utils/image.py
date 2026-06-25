import io
import numpy as np
from PIL import Image

from visfor.utils.errors import CorruptImageError, PDFConversionError, UnsupportedFileTypeError

SUPPORTED_MIME_TYPES = {"image/jpeg", "image/png", "application/pdf"}
MAX_IMAGE_DIMENSION = 4096


def validate_mime(content_type: str) -> None:
    if content_type not in SUPPORTED_MIME_TYPES:
        raise UnsupportedFileTypeError(
            f"Unsupported file type: {content_type}. "
            f"Supported: {', '.join(sorted(SUPPORTED_MIME_TYPES))}"
        )


def load_image(data: bytes, content_type: str) -> Image.Image:
    validate_mime(content_type)
    if content_type == "application/pdf":
        return _pdf_to_image(data)
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
        return img.convert("RGB")
    except Exception as exc:
        raise CorruptImageError(f"Cannot decode image: {exc}") from exc


def _pdf_to_image(data: bytes) -> Image.Image:
    try:
        from pdf2image import convert_from_bytes
    except ImportError as exc:
        raise PDFConversionError("pdf2image not installed") from exc
    try:
        pages = convert_from_bytes(data, dpi=200, first_page=1, last_page=1)
        if not pages:
            raise PDFConversionError("PDF produced no pages")
        return pages[0].convert("RGB")
    except PDFConversionError:
        raise
    except Exception as exc:
        raise PDFConversionError(f"PDF conversion failed: {exc}") from exc


def resize_safe(img: Image.Image, max_dim: int = MAX_IMAGE_DIMENSION) -> Image.Image:
    w, h = img.size
    if max(w, h) <= max_dim:
        return img
    ratio = max_dim / max(w, h)
    return img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)


def to_numpy(img: Image.Image) -> np.ndarray:
    return np.array(img)
