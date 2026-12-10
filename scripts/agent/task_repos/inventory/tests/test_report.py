from inventory.models import Inventory, Item
from inventory.report import format_money, low_stock_alert, stock_table


def test_format_money():
    assert format_money(1234.5) == "$1,234.50"
    assert format_money(-3) == "-$3.00"


def test_stock_table():
    inv = Inventory()
    inv.add(Item("Z9", "zucchini", 1.25, 4))
    inv.add(Item("A1", "apple", 0.5, 10))
    lines = stock_table(inv).split("\n")
    assert lines[1].startswith("A1")
    assert lines[2].startswith("Z9")
    assert lines[-1].endswith("$10.00")


def test_low_stock_alert():
    inv = Inventory()
    inv.add(Item("A1", "apple", 0.5, 10))
    assert low_stock_alert(inv) == "All items in stock."
    inv.add(Item("B2", "bread", 2.0, 1))
    assert low_stock_alert(inv) == "Low stock: B2"
