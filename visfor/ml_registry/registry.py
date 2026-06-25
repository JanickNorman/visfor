from visfor.config import settings
from visfor.extraction.ocr import OCREngine
from visfor.ml_registry.isolation_adapter import IsolationForestAdapter
from visfor.ml_registry.resnet_adapter import ResNet50Adapter
from visfor.utils.logging import get_logger

logger = get_logger(__name__)


class ModelRegistry:
    def __init__(self):
        self._resnet = ResNet50Adapter(
            weights_dir=settings.weights_dir,
            fallback_enabled=settings.resnet_fallback_enabled,
        )
        self._isolation = IsolationForestAdapter(
            weights_dir=settings.weights_dir,
            n_estimators=settings.isolation_n_estimators,
            contamination=settings.isolation_contamination,
        )
        self._ocr = OCREngine(languages=settings.ocr_languages)
        self._initialized = False

    def initialize(self) -> None:
        if self._initialized:
            return
        self._resnet.load()
        self._isolation.load()
        # OCR is lazy-initialized on first use — no action needed here
        self._initialized = True

    def get_resnet(self) -> ResNet50Adapter:
        if not self._initialized:
            self.initialize()
        return self._resnet

    def get_isolation_forest(self) -> IsolationForestAdapter:
        if not self._initialized:
            self.initialize()
        return self._isolation

    def get_ocr(self) -> OCREngine:
        if not self._initialized:
            self.initialize()
        return self._ocr

    def health(self) -> dict[str, str]:
        return {
            "resnet50": self._resnet.status.value,
            "isolation_forest": self._isolation.status.value,
        }
