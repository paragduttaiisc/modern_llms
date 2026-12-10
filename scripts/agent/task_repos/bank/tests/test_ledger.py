import pytest

from bank.account import InsufficientFunds
from bank.ledger import Ledger


def make():
    led = Ledger()
    led.open("ann", 10_000)
    led.open("bob", 500)
    led.open("cid", 0)
    return led


def test_open_twice():
    with pytest.raises(ValueError):
        make().open("ann")


def test_free_then_fee():
    led = make()
    for _ in range(3):
        led.transfer("ann", "cid", 100)
    assert led.accounts["ann"].balance == 9_700
    led.transfer("ann", "cid", 100)
    assert led.accounts["ann"].balance == 9_575
    assert led.accounts["cid"].balance == 400
    assert led.transfers_by("ann") == 4


def test_transfer_errors():
    led = make()
    with pytest.raises(ValueError):
        led.transfer("ann", "ann", 1)
    with pytest.raises(InsufficientFunds):
        led.transfer("bob", "cid", 501)
    led.transfer("bob", "cid", 500)
    assert led.accounts["bob"].balance == 0


def test_totals():
    led = make()
    assert led.total_deposits() == 10_500
    assert led.richest() == ["ann"]
    assert led.richest(3) == ["ann", "bob", "cid"]
