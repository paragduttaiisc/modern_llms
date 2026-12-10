from dataclasses import dataclass, field


@dataclass
class Item:
    sku: str
    name: str
    unit_price: float
    quantity: int = 0
    tags: list[str] = field(default_factory=list)

    def total_value(self) -> float:
        return self.unit_price * self.quantity

    def is_low_stock(self, threshold: int = 5) -> bool:
        return self.quantity < threshold


class Inventory:
    def __init__(self):
        self.items: dict[str, Item] = {}

    def add(self, item: Item) -> None:
        if item.sku in self.items:
            raise ValueError(f"duplicate sku {item.sku}")
        self.items[item.sku] = item

    def restock(self, sku: str, amount: int) -> int:
        if amount <= 0:
            raise ValueError("amount must be positive")
        item = self.items[sku]
        item.quantity += amount
        return item.quantity

    def remove_stock(self, sku: str, amount: int) -> int:
        item = self.items[sku]
        if amount > item.quantity:
            raise ValueError("not enough stock")
        item.quantity -= amount
        return item.quantity

    def low_stock(self, threshold: int = 5) -> list[str]:
        return sorted(sku for sku, item in self.items.items() if item.is_low_stock(threshold))

    def total_value(self) -> float:
        return sum(item.total_value() for item in self.items.values())

    def by_tag(self, tag: str) -> list[Item]:
        return [item for item in self.items.values() if tag in item.tags]
