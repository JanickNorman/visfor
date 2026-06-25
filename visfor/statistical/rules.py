from visfor.config import settings
from visfor.schemas.extraction import ReceiptData
from visfor.schemas.statistical import RuleResult, RuleViolation

_PPN_TOLERANCE = 0.02  # allow 2% deviation from 11%


class RuleEngine:
    def check(self, receipt: ReceiptData) -> RuleResult:
        violations: list[RuleViolation] = []

        # Rule 1: PPN should be 11% if both subtotal and tax are present
        if receipt.subtotal and receipt.tax is not None:
            if receipt.subtotal > 0:
                effective_rate = receipt.tax / receipt.subtotal
                if abs(effective_rate - settings.ppn_rate) > _PPN_TOLERANCE:
                    violations.append(RuleViolation(
                        rule="ppn_rate_mismatch",
                        detail=(
                            f"Effective tax rate {effective_rate:.1%} deviates from "
                            f"expected PPN {settings.ppn_rate:.1%}"
                        ),
                    ))

        # Rule 2: Tax must not be zero when subtotal is substantial
        if receipt.subtotal and receipt.subtotal > 100_000:
            if receipt.tax == 0:
                violations.append(RuleViolation(
                    rule="zero_tax_on_large_subtotal",
                    detail=f"Tax is 0 but subtotal is {receipt.subtotal:,.0f} IDR",
                ))

        # Rule 3: Total must be >= subtotal
        if receipt.total is not None and receipt.subtotal is not None:
            if receipt.total < receipt.subtotal:
                violations.append(RuleViolation(
                    rule="total_less_than_subtotal",
                    detail=(
                        f"Total {receipt.total:,.0f} < subtotal {receipt.subtotal:,.0f} IDR"
                    ),
                ))

        # Rule 4: Negative amounts are suspicious
        for field, value in [
            ("subtotal", receipt.subtotal),
            ("tax", receipt.tax),
            ("total", receipt.total),
        ]:
            if value is not None and value < 0:
                violations.append(RuleViolation(
                    rule="negative_amount",
                    detail=f"Field '{field}' has negative value: {value}",
                ))

        # Rule 5: Line item unit prices must be positive
        for i, item in enumerate(receipt.line_items):
            if item.unit_price is not None and item.unit_price <= 0:
                violations.append(RuleViolation(
                    rule="non_positive_unit_price",
                    detail=f"Line item {i+1} '{item.description}' has price {item.unit_price}",
                ))

        return RuleResult(
            violations=violations,
            all_pass=len(violations) == 0,
        )
