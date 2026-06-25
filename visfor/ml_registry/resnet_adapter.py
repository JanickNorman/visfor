import os
import numpy as np
from visfor.schemas.forensics import ModelStatus
from visfor.utils.logging import get_logger

logger = get_logger(__name__)


class ResNet50Adapter:
    def __init__(self, weights_dir: str, fallback_enabled: bool = True):
        self._weights_dir = weights_dir
        self._fallback_enabled = fallback_enabled
        self._model = None
        self._status: ModelStatus = ModelStatus.UNAVAILABLE

    def load(self) -> None:
        custom_path = os.path.join(self._weights_dir, "resnet50_noise.pth")
        try:
            import torch
            import torchvision.models as models

            if os.path.exists(custom_path):
                model = models.resnet50()
                model.fc = torch.nn.Identity()
                model.load_state_dict(torch.load(custom_path, map_location="cpu"))
                model.eval()
                self._model = model
                self._status = ModelStatus.LOADED
                logger.info("ResNet-50 custom weights loaded", path=custom_path)
                return

            if self._fallback_enabled:
                model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
                model.fc = torch.nn.Identity()
                model.eval()
                self._model = model
                self._status = ModelStatus.FALLBACK
                logger.info("ResNet-50 ImageNet fallback loaded")
                return
        except Exception as exc:
            logger.warning("ResNet-50 unavailable, using algorithmic fallback", error=str(exc))

        self._status = ModelStatus.UNAVAILABLE

    @property
    def status(self) -> ModelStatus:
        return self._status

    def is_operational(self) -> bool:
        return self._status in (ModelStatus.LOADED, ModelStatus.FALLBACK)

    def predict_splice_probability(self, noise_residual: np.ndarray) -> float:
        if self._model is not None:
            return self._cnn_predict(noise_residual)
        return self._algorithmic_predict(noise_residual)

    def _cnn_predict(self, residual: np.ndarray) -> float:
        try:
            import torch
            from torchvision import transforms

            transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])

            # Split residual into quadrants and compare feature variance
            h, w = residual.shape[:2]
            quadrants = [
                residual[:h//2, :w//2],
                residual[:h//2, w//2:],
                residual[h//2:, :w//2],
                residual[h//2:, w//2:],
            ]

            features = []
            for q in quadrants:
                if q.size == 0:
                    continue
                if q.ndim == 2:
                    q = np.stack([q] * 3, axis=-1)
                tensor = transform(q.astype(np.uint8)).unsqueeze(0)
                with torch.no_grad():
                    feat = self._model(tensor).numpy().flatten()
                features.append(feat)

            if len(features) < 2:
                return 0.5

            # High variance across quadrant features → splice
            stacked = np.stack(features)
            inter_quadrant_variance = float(np.mean(np.var(stacked, axis=0)))
            # Normalize: experimentally, variance > 0.5 suggests inconsistency
            return float(min(1.0, inter_quadrant_variance / 0.5))
        except Exception as exc:
            logger.warning("CNN prediction failed, using algorithmic fallback", error=str(exc))
            return self._algorithmic_predict(residual)

    def _algorithmic_predict(self, residual: np.ndarray) -> float:
        # Median Absolute Deviation noise uniformity test across image quadrants
        if residual.ndim == 3:
            gray = residual.mean(axis=2)
        else:
            gray = residual.astype(float)

        h, w = gray.shape
        quadrant_mads = []
        for r_slice, c_slice in [
            (slice(None, h//2), slice(None, w//2)),
            (slice(None, h//2), slice(w//2, None)),
            (slice(h//2, None), slice(None, w//2)),
            (slice(h//2, None), slice(w//2, None)),
        ]:
            q = gray[r_slice, c_slice]
            if q.size > 0:
                median = np.median(q)
                mad = np.median(np.abs(q - median))
                quadrant_mads.append(mad)

        if len(quadrant_mads) < 2:
            return 0.0

        # High variance between quadrant MADs → noise inconsistency → splice
        inter_mad_std = float(np.std(quadrant_mads))
        return float(min(1.0, inter_mad_std / 10.0))
