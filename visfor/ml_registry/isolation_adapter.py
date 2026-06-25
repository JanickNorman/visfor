import os
import pickle
import numpy as np
from visfor.schemas.forensics import ModelStatus
from visfor.utils.logging import get_logger

logger = get_logger(__name__)

FEATURE_NAMES = [
    "tax_to_subtotal_ratio",
    "total_to_subtotal_ratio",
    "item_count",
    "mean_unit_price",
    "price_round_number_ratio",
    "unique_qty_count",
]


def _synthetic_training_data(n: int = 500) -> np.ndarray:
    rng = np.random.default_rng(42)
    tax_ratio = rng.normal(0.11, 0.005, n).clip(0.10, 0.12)
    total_ratio = 1 + tax_ratio + rng.normal(0, 0.002, n).clip(-0.005, 0.005)
    item_count = rng.integers(1, 15, n).astype(float)
    mean_price = rng.lognormal(np.log(50_000), 0.8, n)
    round_ratio = rng.beta(5, 2, n)
    unique_qty = rng.integers(1, 5, n).astype(float)
    return np.column_stack([tax_ratio, total_ratio, item_count, mean_price, round_ratio, unique_qty])


class IsolationForestAdapter:
    def __init__(self, weights_dir: str, n_estimators: int = 100, contamination: float = 0.05):
        self._weights_dir = weights_dir
        self._n_estimators = n_estimators
        self._contamination = contamination
        self._model = None
        self._status: ModelStatus = ModelStatus.UNAVAILABLE

    def load(self) -> None:
        pkl_path = os.path.join(self._weights_dir, "isolation_forest.pkl")
        try:
            from sklearn.ensemble import IsolationForest

            if os.path.exists(pkl_path):
                with open(pkl_path, "rb") as f:
                    self._model = pickle.load(f)
                self._status = ModelStatus.LOADED
                logger.info("IsolationForest loaded from disk", path=pkl_path)
                return

            # Fit on synthetic priors as fallback
            X = _synthetic_training_data()
            model = IsolationForest(
                n_estimators=self._n_estimators,
                contamination=self._contamination,
                random_state=42,
            )
            model.fit(X)
            self._model = model
            self._status = ModelStatus.FALLBACK
            logger.info("IsolationForest fitted on synthetic priors (FALLBACK)")
        except ImportError:
            logger.warning("scikit-learn not available; IsolationForest UNAVAILABLE")
            self._status = ModelStatus.UNAVAILABLE
        except Exception as exc:
            logger.warning("IsolationForest load/fit failed", error=str(exc))
            self._status = ModelStatus.UNAVAILABLE

    @property
    def status(self) -> ModelStatus:
        return self._status

    def is_operational(self) -> bool:
        return self._model is not None

    def score_features(self, features: dict[str, float]) -> float:
        if self._model is None:
            return 0.5

        row = np.array([[features.get(f, 0.0) for f in FEATURE_NAMES]])
        # IsolationForest.score_samples returns negative values; more negative = more anomalous
        raw = float(self._model.score_samples(row)[0])
        # Normalize: typical range is roughly -0.7 to -0.4
        # Map so that -0.7 (very anomalous) → 1.0 and -0.3 (normal) → 0.0
        normalized = (raw - (-0.3)) / ((-0.7) - (-0.3))
        return float(np.clip(normalized, 0.0, 1.0))
