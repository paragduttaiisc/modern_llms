TAX_RATE = 0.08
BULK_THRESHOLD = 10
BULK_DISCOUNT = 0.1


def apply_discount(price: float, percent: float) -> float:
    if not 0 <= percent <= 100:
        raise ValueError("percent must be between 0 and 100")
    return price * (1 - percent / 100)


def bulk_price(unit_price: float, quantity: int) -> float:
    total = unit_price * quantity
    if quantity >= BULK_THRESHOLD:
        total = total * (1 - BULK_DISCOUNT)
    return round(total, 2)


def with_tax(amount: float, rate: float = TAX_RATE) -> float:
    return round(amount * (1 + rate), 2)


def order_total(lines: list[tuple[float, int]], coupon_percent: float = 0) -> float:
    subtotal = sum(bulk_price(price, qty) for price, qty in lines)
    subtotal = apply_discount(subtotal, coupon_percent)
    return with_tax(subtotal)
