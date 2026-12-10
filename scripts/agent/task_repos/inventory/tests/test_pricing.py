import pytest

from inventory.pricing import apply_discount, bulk_price, order_total, with_tax


def test_discount():
    assert apply_discount(200, 25) == 150
    assert apply_discount(80, 0) == 80
    assert apply_discount(80, 100) == 0
    with pytest.raises(ValueError):
        apply_discount(10, 120)


def test_bulk_price():
    assert bulk_price(2.0, 9) == 18.0
    assert bulk_price(2.0, 10) == 18.0
    assert bulk_price(1.0, 20) == 18.0


def test_tax():
    assert with_tax(100) == 108.0
    assert with_tax(50, 0.2) == 60.0


def test_order_total():
    assert order_total([(2.0, 10), (1.0, 2)]) == round(20 * 1.08, 2)
    assert order_total([(10.0, 1)], coupon_percent=50) == 5.4
