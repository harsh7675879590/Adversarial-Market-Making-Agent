"""Simulated market participants. All randomness flows through the Market's seeded RNG."""
from __future__ import annotations

import math
from collections import deque

from .types import Side

BIG = 10**9


class NoiseTrader:
    """Uninformed flow: random-side market orders. This is where a market maker earns its spread."""
    name = "noise"

    def __init__(self, rate: float = 0.7, orders: int = 2, max_qty: int = 3) -> None:
        self.rate, self.orders, self.max_qty = rate, orders, max_qty

    def act(self, m) -> None:
        for _ in range(self.orders):
            if m.rng.random() < self.rate:
                side = Side.BUY if m.rng.random() < 0.5 else Side.SELL
                qty = m.rng.randint(1, self.max_qty)
                m.submit(self.name, side, BIG if side is Side.BUY else 1, qty, ioc=True)


class InformedTrader:
    """Toxic flow: sees the true value and only trades when a quote is stale by >= `edge` ticks.
    Every fill it gets is, by construction, a loss for the counterparty."""
    name = "informed"

    def __init__(self, rate: float = 0.35, edge: float = 1.0, size: int = 4) -> None:
        self.rate, self.edge, self.size = rate, edge, size

    def act(self, m) -> None:
        if m.rng.random() > self.rate:
            return
        bid, ask, v = m.book.best_bid(), m.book.best_ask(), m.v
        if ask is not None and v - ask >= self.edge:
            m.submit(self.name, Side.BUY, int(math.floor(v)), self.size, ioc=True)
        elif bid is not None and bid - v >= self.edge:
            m.submit(self.name, Side.SELL, int(math.ceil(v)), self.size, ioc=True)


class MomentumTrader:
    """Chases the last move of the mid price; creates one-directional pressure without private info."""
    name = "momentum"

    def __init__(self, rate: float = 0.25, size: int = 2, window: int = 3) -> None:
        self.rate, self.size, self.window = rate, size, window
        self._mids: deque[float] = deque(maxlen=window + 1)

    def act(self, m) -> None:
        bid, ask = m.book.best_bid(), m.book.best_ask()
        if bid is None or ask is None:
            return
        self._mids.append((bid + ask) / 2)
        if len(self._mids) <= self.window or m.rng.random() > self.rate:
            return
        drift = self._mids[-1] - self._mids[0]
        if drift >= 1.0:
            m.submit(self.name, Side.BUY, BIG, self.size, ioc=True)
        elif drift <= -1.0:
            m.submit(self.name, Side.SELL, 1, self.size, ioc=True)


class RivalMM:
    """Competing fixed-spread market maker quoting around a lagged, noisy view of fair value."""

    def __init__(self, name: str, half_spread: int = 2, size: int = 3, lag: int = 1,
                 noise: float = 0.3) -> None:
        self.name, self.h, self.size, self.lag, self.noise = name, half_spread, size, lag, noise

    def act(self, m) -> None:
        m.book.cancel_all(self.name)
        belief = m.v_hist[max(0, len(m.v_hist) - 1 - self.lag)] + m.rng.gauss(0, self.noise)
        bid, ask = int(math.floor(belief - self.h)), int(math.ceil(belief + self.h))
        if ask <= bid:
            ask = bid + 1
        m.submit(self.name, Side.BUY, bid, self.size)
        m.submit(self.name, Side.SELL, ask, self.size)
