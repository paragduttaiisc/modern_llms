import pytest

from bank.interest import compound, simple_interest, years_to_double


def test_simple():
    assert simple_interest(10_000, 0.05, 2) == 1_000


def test_compound():
    assert compound(10_000, 0.12, 1) == 11_268
    assert compound(10_000, 0.1, 2, periods_per_year=1) == 12_100
    with pytest.raises(ValueError):
        compound(1, 0.1, 1, periods_per_year=0)


def test_double():
    assert years_to_double(0.1) == 8
    assert years_to_double(1.0) == 1
    with pytest.raises(ValueError):
        years_to_double(0)
