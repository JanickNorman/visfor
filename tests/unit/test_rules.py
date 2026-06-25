import pytest
from visfor.schemas.extraction import LineItem, ReceiptData
from visfor.statistical.rules import RuleEngine


@pytest.fixture
def engine():
    return RuleEngine()


def make_receipt(**kwargs):
    return ReceiptData(**kwargs)


def test_clean_receipt_no_violations(engine):
    r = make_receipt(subtotal=1_000_000, tax=110_000, total=1_110_000)
    result = engine.check(r)
    assert result.all_pass is True
    assert result.violations == []


def test_wrong_ppn_rate_flagged(engine):
    # 5% tax instead of 11%
    r = make_receipt(subtotal=1_000_000, tax=50_000, total=1_050_000)
    result = engine.check(r)
    assert not result.all_pass
    assert any(v.rule == "ppn_rate_mismatch" for v in result.violations)


def test_zero_tax_on_large_subtotal(engine):
    r = make_receipt(subtotal=500_000, tax=0, total=500_000)
    result = engine.check(r)
    assert any(v.rule == "zero_tax_on_large_subtotal" for v in result.violations)


def test_total_less_than_subtotal(engine):
    r = make_receipt(subtotal=1_000_000, tax=110_000, total=900_000)
    result = engine.check(r)
    assert any(v.rule == "total_less_than_subtotal" for v in result.violations)


def test_negative_amount_flagged(engine):
    r = make_receipt(subtotal=-1_000, tax=None, total=None)
    result = engine.check(r)
    assert any(v.rule == "negative_amount" for v in result.violations)
