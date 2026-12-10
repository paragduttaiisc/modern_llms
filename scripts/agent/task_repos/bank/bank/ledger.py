from .account import Account, InsufficientFunds

FEE_CENTS = 25
FREE_TRANSFERS = 3


class Ledger:
    def __init__(self):
        self.accounts: dict[str, Account] = {}
        self.transfers: list[tuple[str, str, int]] = []

    def open(self, owner: str, balance: int = 0, overdraft_limit: int = 0) -> Account:
        if owner in self.accounts:
            raise ValueError(f"{owner} already has an account")
        acct = Account(owner, balance, overdraft_limit)
        self.accounts[owner] = acct
        return acct

    def transfers_by(self, owner: str) -> int:
        return sum(1 for src, _, _ in self.transfers if src == owner)

    def fee_for(self, owner: str) -> int:
        return 0 if self.transfers_by(owner) < FREE_TRANSFERS else FEE_CENTS

    def transfer(self, src: str, dst: str, amount: int) -> None:
        if src == dst:
            raise ValueError("cannot transfer to the same account")
        a, b = self.accounts[src], self.accounts[dst]
        fee = self.fee_for(src)
        if amount + fee > a.available():
            raise InsufficientFunds(f"{src} cannot transfer {amount}")
        a.withdraw(amount + fee)
        b.deposit(amount)
        self.transfers.append((src, dst, amount))

    def total_deposits(self) -> int:
        return sum(a.balance for a in self.accounts.values())

    def richest(self, n: int = 1) -> list[str]:
        ranked = sorted(self.accounts.values(), key=lambda a: (-a.balance, a.owner))
        return [a.owner for a in ranked[:n]]
