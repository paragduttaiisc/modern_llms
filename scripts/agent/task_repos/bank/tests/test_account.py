import pytest

from bank.account import Account, InsufficientFunds


def test_deposit_withdraw():
    a = Account("ann", 1000)
    assert a.deposit(500) == 1500
    assert a.withdraw(1500) == 0
    assert a.history == [("deposit", 500), ("withdraw", 1500)]
    with pytest.raises(InsufficientFunds):
        a.withdraw(1)


def test_invalid_amounts():
    a = Account("ann")
    with pytest.raises(ValueError):
        a.deposit(0)
    with pytest.raises(ValueError):
        a.withdraw(-5)
    with pytest.raises(ValueError):
        Account("bob", -1)


def test_overdraft():
    a = Account("ann", 100, overdraft_limit=50)
    assert a.available() == 150
    assert a.withdraw(150) == -50
    assert a.is_overdrawn()
    assert not Account("bob").is_overdrawn()
