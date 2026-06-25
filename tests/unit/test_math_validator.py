import pytest
from visfor.schemas.extraction import LineItem, ReceiptData
from visfor.statistical.math_validator import MathValidator


def make_receipt(subtotal=None, tax=None, total=None, items=None):
    return ReceiptData(
        subtotal=subtotal,
        tax=tax,
        total=total,
        line_items=items or [],
    )


@pytest.fixture
def validator():
    return MathValidator(tolerance=0.01)


def test_all_pass_correct_receipt(validator):
    items = [
        LineItem(description="Item A", qty=2, unit_price=500_000, subtotal=1_000_000),
        LineItem(description="Item B", qty=1, unit_price=500_000, subtotal=500_000),
    ]
    receipt = make_receipt(
        subtotal=1_500_000,
        tax=165_000,   # 11% of 1_500_000
        total=1_665_000,
        items=items,
    )
    result = validator.validate(receipt)
    assert result.all_pass is True
    assert result.line_items_sum_check.passed
    assert result.tax_check.passed
    assert result.total_check.passed


def test_wrong_tax(validator):
    receipt = make_receipt(subtotal=1_000_000, tax=50_000, total=1_050_000)
    result = validator.validate(receipt)
    assert result.tax_check.passed is False


def test_wrong_total(validator):
    receipt = make_receipt(subtotal=1_000_000, tax=110_000, total=2_000_000)
    result = validator.validate(receipt)
    assert result.total_check.passed is False


def test_no_financial_data_skipped(validator):
    receipt = make_receipt()
    result = validator.validate(receipt)
    assert result.checks_skipped is True
    assert result.all_pass is True


def test_tolerance_accepted(validator):
    # 1% rounding tolerance: 110_000 vs expected 110_000 * 1.005 = within 1%
    receipt = make_receipt(subtotal=1_000_000, tax=110_500, total=1_110_500)
    result = validator.validate(receipt)
    # tax 110_500 / 1_000_000 = 11.05% which is within 1% tolerance of 11%
    assert result.tax_check.passed is True
