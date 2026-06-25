from visfor.config import settings
from visfor.schemas.extraction import ReceiptData
from visfor.schemas.statistical import CheckResult, ValidationResult


class MathValidator:
    def __init__(self, tolerance: float = 0.01):
        self._tolerance = tolerance

    def validate(self, receipt: ReceiptData) -> ValidationResult:
        # If we have no financial data, skip all checks
        if receipt.subtotal is None and receipt.tax is None and receipt.total is None:
            skipped = CheckResult(passed=True, note="no financial data extracted")
            return ValidationResult(
                line_items_sum_check=skipped,
                tax_check=skipped,
                total_check=skipped,
                all_pass=True,
                checks_skipped=True,
            )

        items_check = self._check_line_items(receipt)
        tax_check = self._check_tax(receipt)
        total_check = self._check_total(receipt)

        all_pass = items_check.passed and tax_check.passed and total_check.passed

        return ValidationResult(
            line_items_sum_check=items_check,
            tax_check=tax_check,
            total_check=total_check,
            all_pass=all_pass,
        )

    def _check_line_items(self, receipt: ReceiptData) -> CheckResult:
        if not receipt.line_items or receipt.subtotal is None:
            return CheckResult(passed=True, note="no line items or subtotal to check")

        computed = sum(it.subtotal or 0 for it in receipt.line_items)
        if computed == 0:
            return CheckResult(passed=True, note="line item subtotals are zero")

        passed = self._within_tolerance(computed, receipt.subtotal)
        return CheckResult(
            passed=passed,
            expected=round(receipt.subtotal, 2),
            actual=round(computed, 2),
            note=None if passed else f"diff={abs(computed - receipt.subtotal):.2f}",
        )

    def _check_tax(self, receipt: ReceiptData) -> CheckResult:
        if receipt.tax is None or receipt.subtotal is None:
            return CheckResult(passed=True, note="tax or subtotal missing")

        expected_tax = receipt.subtotal * settings.ppn_rate
        passed = self._within_tolerance(receipt.tax, expected_tax)
        return CheckResult(
            passed=passed,
            expected=round(expected_tax, 2),
            actual=round(receipt.tax, 2),
            note=f"PPN rate={settings.ppn_rate}" if not passed else None,
        )

    def _check_total(self, receipt: ReceiptData) -> CheckResult:
        if receipt.total is None:
            return CheckResult(passed=True, note="total not found")

        subtotal = receipt.subtotal or 0
        tax = receipt.tax or 0
        expected = subtotal + tax

        if expected == 0:
            return CheckResult(passed=True, note="subtotal and tax both zero/missing")

        passed = self._within_tolerance(receipt.total, expected)
        return CheckResult(
            passed=passed,
            expected=round(expected, 2),
            actual=round(receipt.total, 2),
            note=None if passed else f"diff={abs(receipt.total - expected):.2f}",
        )

    def _within_tolerance(self, a: float, b: float) -> bool:
        if b == 0:
            return a == 0
        return abs(a - b) / abs(b) <= self._tolerance
