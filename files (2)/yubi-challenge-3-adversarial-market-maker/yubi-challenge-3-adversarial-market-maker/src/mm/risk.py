"""Independent risk layer. Sits between ANY strategy and the exchange, so safety does not
depend on strategy correctness. Invariants enforced here:
  I1  |inventory| <= max_inv at all times (quote sizes are clipped to remaining capacity)
  I2  own bid < own ask (never self-crossed), and quotes are post-only (never cross the book)
  I3  no order > max_order_qty, no NaN/inf/non-positive prices, no price outside the band
  I4  kill switch: drawdown breach halts quoting permanently for the episode
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .types import Quotes


@dataclass(frozen=True)
class RiskLimits:
    max_inv: int = 20
    max_order_qty: int = 10
    max_drawdown: float = 20_000.0   # in tick*lot units; None-like large value disables
    price_band: int = 50             # max ticks away from the reference mid


class RiskGuard:
    def __init__(self, limits: RiskLimits = RiskLimits()) -> None:
        self.limits = limits
        self.halted = False
        self._peak = 0.0
        self.violations_blocked = 0  # how many strategy outputs had to be corrected

    def _valid_px(self, px) -> bool:
        return px is not None and isinstance(px, (int, float)) and math.isfinite(px) and px >= 1

    def apply(self, q: Quotes, inventory: int, best_bid: int | None, best_ask: int | None,
              equity: float) -> Quotes:
        L = self.limits
        self._peak = max(self._peak, equity)
        if self.halted or (self._peak - equity) > L.max_drawdown:
            self.halted = True
            return Quotes.none()

        bid_px, ask_px = q.bid_px, q.ask_px
        bid_qty = min(int(q.bid_qty), L.max_order_qty, L.max_inv - inventory)
        ask_qty = min(int(q.ask_qty), L.max_order_qty, L.max_inv + inventory)
        if not self._valid_px(bid_px) or bid_qty <= 0:
            bid_px, bid_qty = None, 0
        if not self._valid_px(ask_px) or ask_qty <= 0:
            ask_px, ask_qty = None, 0
        if bid_px is not None:
            bid_px = int(math.floor(bid_px))
        if ask_px is not None:
            ask_px = int(math.ceil(ask_px))

        # price band around reference mid (fat-finger protection)
        if best_bid is not None and best_ask is not None:
            ref = (best_bid + best_ask) / 2
            if bid_px is not None and abs(bid_px - ref) > L.price_band:
                bid_px, bid_qty = None, 0
            if ask_px is not None and abs(ask_px - ref) > L.price_band:
                ask_px, ask_qty = None, 0

        # post-only: never lift/hit the existing book
        if bid_px is not None and best_ask is not None:
            bid_px = min(bid_px, best_ask - 1)
        if ask_px is not None and best_bid is not None:
            ask_px = max(ask_px, best_bid + 1)
        # never self-cross
        if bid_px is not None and ask_px is not None and bid_px >= ask_px:
            ask_px = bid_px + 1
        if bid_px is not None and bid_px < 1:
            bid_px, bid_qty = None, 0

        out = Quotes(bid_px, bid_qty, ask_px, ask_qty)
        if out != q:
            self.violations_blocked += 1
        return out
