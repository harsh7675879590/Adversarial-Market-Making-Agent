"""Double-entry ledger. Every fill moves cash and inventory between exactly two owners."""
from __future__ import annotations

from collections import defaultdict

from .types import Fill, Side


class Ledger:
    def __init__(self) -> None:
        self.cash: dict[str, int] = defaultdict(int)
        self.inv: dict[str, int] = defaultdict(int)

    def apply(self, f: Fill) -> None:
        buyer, seller = (f.taker, f.maker) if f.taker_side is Side.BUY else (f.maker, f.taker)
        value = f.price * f.qty
        self.cash[buyer] -= value
        self.inv[buyer] += f.qty
        self.cash[seller] += value
        self.inv[seller] -= f.qty

    def is_zero_sum(self) -> bool:
        return sum(self.cash.values()) == 0 and sum(self.inv.values()) == 0
