from visfor.ml_registry.isolation_adapter import FEATURE_NAMES
from visfor.ml_registry.registry import ModelRegistry
from visfor.schemas.extraction import ReceiptData
from visfor.schemas.statistical import AnomalyResult
from visfor.utils.logging import get_logger

logger = get_logger(__name__)

# A price is "suspiciously round" if divisible by 500 (IDR common rounding)
_ROUND_DIVISOR = 500


class IsolationForestDetector:
    def __init__(self, registry: ModelRegistry):
        self._registry = registry

    def score(self, receipt: ReceiptData) -> AnomalyResult:
        adapter = self._registry.get_isolation_forest()
        features = self._extract_features(receipt)

        if not adapter.is_operational():
            return AnomalyResult(
                anomaly_score=0.5,
                model_status=adapter.status,
                feature_values=features,
            )

        anomaly_score = adapter.score_features(features)
        flagged = self._flag_features(features)

        return AnomalyResult(
            anomaly_score=round(anomaly_score, 4),
            model_status=adapter.status,
            flagged_features=flagged,
            feature_values={k: round(v, 4) for k, v in features.items()},
        )

    def _extract_features(self, receipt: ReceiptData) -> dict[str, float]:
        subtotal = receipt.subtotal or 0.0
        tax = receipt.tax or 0.0
        total = receipt.total or 0.0
        items = receipt.line_items

        tax_ratio = (tax / subtotal) if subtotal > 0 else 0.0
        total_ratio = (total / subtotal) if subtotal > 0 else 0.0
        item_count = float(len(items))

        prices = [it.unit_price for it in items if it.unit_price and it.unit_price > 0]
        mean_price = sum(prices) / len(prices) if prices else 0.0

        round_count = sum(1 for p in prices if p % _ROUND_DIVISOR == 0)
        round_ratio = round_count / len(prices) if prices else 0.0

        qtys = {it.qty for it in items if it.qty is not None}
        unique_qty = float(len(qtys))

        return {
            "tax_to_subtotal_ratio": tax_ratio,
            "total_to_subtotal_ratio": total_ratio,
            "item_count": item_count,
            "mean_unit_price": mean_price,
            "price_round_number_ratio": round_ratio,
            "unique_qty_count": unique_qty,
        }

    def _flag_features(self, features: dict[str, float]) -> list[str]:
        flagged = []
        tax_ratio = features.get("tax_to_subtotal_ratio", 0)
        if tax_ratio > 0 and abs(tax_ratio - 0.11) > 0.03:
            flagged.append("tax_to_subtotal_ratio")
        if features.get("price_round_number_ratio", 0) > 0.9 and features.get("item_count", 0) > 3:
            flagged.append("price_round_number_ratio")
        if features.get("total_to_subtotal_ratio", 0) > 0 and abs(
            features.get("total_to_subtotal_ratio", 1.11) - 1.11
        ) > 0.05:
            flagged.append("total_to_subtotal_ratio")
        return flagged
