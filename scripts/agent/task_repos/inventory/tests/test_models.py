import pytest

from inventory.models import Inventory, Item


def make_inv():
    inv = Inventory()
    inv.add(Item("A1", "apple", 0.5, 10, ["fruit"]))
    inv.add(Item("B2", "bread", 2.0, 3, ["bakery"]))
    inv.add(Item("C3", "cherry", 4.0, 5, ["fruit"]))
    return inv


def test_total_value():
    assert make_inv().total_value() == 0.5 * 10 + 2.0 * 3 + 4.0 * 5


def test_duplicate_sku():
    inv = make_inv()
    with pytest.raises(ValueError):
        inv.add(Item("A1", "again", 1.0))


def test_restock_and_remove():
    inv = make_inv()
    assert inv.restock("B2", 4) == 7
    assert inv.remove_stock("B2", 7) == 0
    with pytest.raises(ValueError):
        inv.remove_stock("B2", 1)
    with pytest.raises(ValueError):
        inv.restock("B2", 0)


def test_low_stock():
    inv = make_inv()
    assert inv.low_stock() == ["B2"]
    assert inv.low_stock(threshold=6) == ["B2", "C3"]


def test_by_tag():
    assert [i.sku for i in make_inv().by_tag("fruit")] == ["A1", "C3"]
