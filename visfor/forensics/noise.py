import numpy as np
from PIL import Image

from visfor.ml_registry.registry import ModelRegistry
from visfor.schemas.forensics import ModelStatus, NoiseResult


class SensorNoiseAnalyzer:
    def __init__(self, registry: ModelRegistry):
        self._registry = registry

    def analyze(self, image: Image.Image) -> NoiseResult:
        adapter = self._registry.get_resnet()

        residual = self._extract_noise_residual(image)
        splice_probability = adapter.predict_splice_probability(residual)

        return NoiseResult(
            splice_probability=round(splice_probability, 4),
            model_status=adapter.status,
            score=round(splice_probability * 100.0, 2),
        )

    def _extract_noise_residual(self, image: Image.Image) -> np.ndarray:
        """Gaussian filter subtraction to isolate sensor noise."""
        from PIL import ImageFilter

        arr = np.array(image.convert("RGB"), dtype=np.float32)
        smoothed = np.array(
            image.convert("RGB").filter(ImageFilter.GaussianBlur(radius=2)),
            dtype=np.float32,
        )
        residual = np.abs(arr - smoothed)
        return np.clip(residual, 0, 255).astype(np.uint8)
