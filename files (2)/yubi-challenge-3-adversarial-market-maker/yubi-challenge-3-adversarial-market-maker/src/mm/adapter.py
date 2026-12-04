"""Boundary between the (unknown) tournament API and our strategy.

The challenge PDF does not specify the tournament interface. Implement `TournamentAdapter` for it
(REST / WebSocket / class-based) and nothing else in the codebase changes. `AgentRunner` is
defensive: malformed or stale feed data never reaches the strategy and never produces an order.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable

from .risk import RiskGuard, RiskLimits
from .types import Fill, Observation, Quotes


class TournamentAdapter(ABC):
    @abstractmethod
    def poll(self) -> dict[str, Any] | None:
        """Return the latest raw market state, e.g.
        {"ts": int, "best_bid": int|None, "best_ask": int|None, "bid_size": int, "ask_size": int,
         "tape": [Fill...], "my_fills": [Fill...], "inventory": int, "cash": int}"""

    @abstractmethod
    def send_quotes(self, quotes: Quotes) -> None:
        """Cancel/replace our resting orders with `quotes`. An all-None Quotes means 'pull everything'."""


def parse_observation(raw: dict[str, Any] | None) -> Observation | None:
    """Strict validation. Returns None for anything we cannot trust."""
    try:
        if raw is None:
            return None
        bb, ba = raw.get("best_bid"), raw.get("best_ask")
        for p in (bb, ba):
            if p is not None and (not isinstance(p, int) or p <= 0):
                return None
        if bb is not None and ba is not None and bb >= ba:
            return None  # crossed/locked book is a feed error
        return Observation(
            ts=int(raw["ts"]), best_bid=bb, best_ask=ba,
            bid_size=max(0, int(raw.get("bid_size", 0))), ask_size=max(0, int(raw.get("ask_size", 0))),
            tape=tuple(raw.get("tape", ())), my_fills=tuple(raw.get("my_fills", ())),
            inventory=int(raw["inventory"]), cash=int(raw.get("cash", 0)),
        )
    except (KeyError, TypeError, ValueError):
        return None


class AgentRunner:
    def __init__(self, adapter: TournamentAdapter, strategy, limits: RiskLimits = RiskLimits(),
                 max_bad_ticks: int = 3) -> None:
        self.adapter, self.strategy = adapter, strategy
        self.guard = RiskGuard(limits)
        self.max_bad_ticks, self.bad_ticks = max_bad_ticks, 0
        self._last_mid = None

    def step(self) -> Quotes:
        obs = parse_observation(self.adapter.poll())
        if obs is None:                      # bad/stale feed -> pull quotes (fail safe)
            self.bad_ticks += 1
            q = Quotes.none()
        else:
            self.bad_ticks = 0
            mid = obs.mid if obs.mid is not None else self._last_mid
            self._last_mid = mid
            equity = obs.cash + obs.inventory * (mid or 0.0)
            q = self.guard.apply(self.strategy.quote(obs), obs.inventory, obs.best_bid, obs.best_ask, equity)
        self.adapter.send_quotes(q)
        return q
