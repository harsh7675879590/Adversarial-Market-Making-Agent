"""Core value types. Prices are integer ticks, quantities are integer lots (no float drift)."""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class Side(IntEnum):
    BUY = 1
    SELL = -1


@dataclass(slots=True)
class Order:
    id: int
    owner: str
    side: Side
    price: int
    qty: int  # remaining quantity
    ts: int


@dataclass(frozen=True, slots=True)
class Fill:
    ts: int
    maker_id: int
    taker_id: int
    maker: str
    taker: str
    taker_side: Side
    price: int
    qty: int


@dataclass(frozen=True, slots=True)
class Quotes:
    """A two-sided quote. `None` price means no quote on that side."""
    bid_px: int | None = None
    bid_qty: int = 0
    ask_px: int | None = None
    ask_qty: int = 0

    @staticmethod
    def none() -> "Quotes":
        return Quotes()


@dataclass(frozen=True, slots=True)
class Observation:
    """Everything a strategy may see. No fundamental value, no hidden agent intent."""
    ts: int
    best_bid: int | None
    best_ask: int | None
    bid_size: int
    ask_size: int
    tape: tuple[Fill, ...]       # all fills in the last step (public)
    my_fills: tuple[Fill, ...]   # own fills in the last step
    inventory: int
    cash: int

    @property
    def mid(self) -> float | None:
        if self.best_bid is None or self.best_ask is None:
            return None
        return (self.best_bid + self.best_ask) / 2.0

    @property
    def microprice(self) -> float | None:
        """Depth-weighted mid: leans toward the thinner side, where price is more likely to go."""
        if self.best_bid is None or self.best_ask is None:
            return None
        tot = self.bid_size + self.ask_size
        if tot == 0:
            return self.mid
        return (self.best_bid * self.ask_size + self.best_ask * self.bid_size) / tot
