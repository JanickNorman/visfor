import threading
import numpy as np
from dataclasses import dataclass

from visfor.config import settings
from visfor.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class OCRTextBlock:
    text: str
    confidence: float
    bounding_box: list[list[int]]


class OCREngine:
    def __init__(self, languages: list[str] | None = None, use_gpu: bool = False):
        self._languages = languages or settings.ocr_languages
        self._use_gpu = use_gpu
        self._reader = None
        self._lock = threading.Lock()
        self._available = True

    def _ensure_reader(self) -> bool:
        if self._reader is not None:
            return True
        if not self._available:
            return False

        with self._lock:
            if self._reader is not None:
                return True
            try:
                import easyocr
                self._reader = easyocr.Reader(
                    self._languages,
                    gpu=self._use_gpu,
                    verbose=False,
                )
                logger.info("EasyOCR reader initialized", languages=self._languages)
                return True
            except ImportError:
                logger.warning("EasyOCR not installed; OCR unavailable")
                self._available = False
                return False
            except Exception as exc:
                logger.warning("EasyOCR init failed, trying English-only", error=str(exc))
                try:
                    import easyocr
                    self._reader = easyocr.Reader(["en"], gpu=False, verbose=False)
                    return True
                except Exception as exc2:
                    logger.error("EasyOCR completely unavailable", error=str(exc2))
                    self._available = False
                    return False

    def extract_text(self, image: np.ndarray) -> list[OCRTextBlock]:
        if not self._ensure_reader():
            return []

        try:
            results = self._reader.readtext(image, detail=1, paragraph=False)
            blocks = []
            for bbox, text, conf in results:
                if text.strip():
                    blocks.append(OCRTextBlock(
                        text=text.strip(),
                        confidence=float(conf),
                        bounding_box=[[int(x), int(y)] for x, y in bbox],
                    ))
            return blocks
        except Exception as exc:
            logger.warning("OCR extraction failed", error=str(exc))
            return []

    @property
    def is_available(self) -> bool:
        return self._available
