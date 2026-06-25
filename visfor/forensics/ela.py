import io
import numpy as np
from PIL import Image

from visfor.config import settings
from visfor.schemas.forensics import ELAResult


class ErrorLevelAnalyzer:
    def __init__(self, quality: int | None = None, amplify: int | None = None):
        self._quality = quality or settings.ela_quality
        self._amplify = amplify or settings.ela_amplify

    def analyze(self, image: Image.Image) -> ELAResult:
        img_rgb = image.convert("RGB")

        buf = io.BytesIO()
        img_rgb.save(buf, format="JPEG", quality=self._quality)
        buf.seek(0)
        resaved = Image.open(buf).convert("RGB")

        original_arr = np.array(img_rgb, dtype=np.float32)
        resaved_arr = np.array(resaved, dtype=np.float32)

        diff = np.abs(original_arr - resaved_arr)
        ela_map = np.clip(diff * self._amplify, 0, 255).astype(np.uint8)

        # Regions with high ELA values indicate potential tampering
        threshold = 20.0
        high_variance_mask = ela_map.max(axis=2) > threshold
        high_variance_count = int(high_variance_mask.sum())
        total_pixels = ela_map.shape[0] * ela_map.shape[1]

        mean_diff = float(diff.mean())
        tamper_probability = min(1.0, high_variance_count / max(total_pixels * 0.01, 1))

        # Cluster factor: if high-ELA regions are spatially concentrated → more suspicious
        if high_variance_count > 0:
            ys, xs = np.where(high_variance_mask)
            spatial_std = float(np.std(xs) + np.std(ys))
            max_std = float(ela_map.shape[1] + ela_map.shape[0])
            concentration = 1.0 - min(1.0, spatial_std / max(max_std * 0.5, 1))
            tamper_probability = min(1.0, tamper_probability * (1 + 0.5 * concentration))

        score = tamper_probability * 100.0

        return ELAResult(
            tamper_probability=round(tamper_probability, 4),
            high_variance_regions=high_variance_count,
            mean_difference=round(mean_diff, 4),
            score=round(score, 2),
        )
