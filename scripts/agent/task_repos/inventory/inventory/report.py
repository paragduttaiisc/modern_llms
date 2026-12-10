from .models import Inventory


def format_money(amount: float) -> str:
    sign = "-" if amount < 0 else ""
    return f"{sign}${abs(amount):,.2f}"


def stock_table(inv: Inventory) -> str:
    rows = [f"{'SKU':<8}{'NAME':<16}{'QTY':>5}{'VALUE':>12}"]
    for sku in sorted(inv.items):
        item = inv.items[sku]
        rows.append(f"{sku:<8}{item.name[:15]:<16}{item.quantity:>5}{format_money(item.total_value()):>12}")
    rows.append(f"{'TOTAL':<29}{format_money(inv.total_value()):>12}")
    return "\n".join(rows)


def low_stock_alert(inv: Inventory, threshold: int = 5) -> str:
    skus = inv.low_stock(threshold)
    if not skus:
        return "All items in stock."
    return "Low stock: " + ", ".join(skus)
