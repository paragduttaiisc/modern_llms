def simple_interest(principal: int, rate: float, years: int) -> int:
    return round(principal * rate * years)


def compound(principal: int, rate: float, years: int, periods_per_year: int = 12) -> int:
    if periods_per_year < 1:
        raise ValueError("periods_per_year must be at least 1")
    amount = principal * (1 + rate / periods_per_year) ** (periods_per_year * years)
    return round(amount)


def years_to_double(rate: float) -> int:
    """Whole years of annual compounding until the balance at least doubles."""
    if rate <= 0:
        raise ValueError("rate must be positive")
    years, amount = 0, 1.0
    while amount < 2:
        amount *= 1 + rate
        years += 1
    return years
