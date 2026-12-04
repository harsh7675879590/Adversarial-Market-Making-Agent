"""Quoting strategies.

AvellanedaMM  - inventory-aware quoting (Avellaneda-Stoikov) + adverse-selection defence:
    reservation price   r  = fair - q * gamma * sigma^2 * tau
    half spread         h  = 0.5 * (gamma*sigma^2*tau + (2/gamma) * ln(1 + gamma/k)) + beta * toxicity
    fair                    = microprice + lambda * EWMA(signed aggressor flow)
    toxicity                = max(0, -EWMA(markout)) / scale      (markout = post-fill price move vs us)
When toxicity is high the agent widens, shrinks size, and finally pulls quotes for a cooldown.
FixedSpreadMM - naive baseline around mid.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace

from .types import Observation, Quotes, Side


@dataclass(frozen=True)
class MMConfig:
    gamma: float = 0.1            # risk aversion
    k: float = 1.5                # order-arrival decay (book depth) parameter
    tau: float = 1.0              # effective horizon
    base_size: int = 2
    sigma_alpha: float = 0.05     # EWMA weight for variance of mid changes
    sigma2_init: float = 0.25
    flow_alpha: float = 0.2
    flow_lambda: float = 0.25     # fair-value shift per unit of signed-flow EWMA
    markout_horizon: int = 3
    markout_alpha: float = 0.15
    markout_decay: float = 0.97   # decays stale toxicity toward 0 when no fills are observed
    tox_beta: float = 2.0
    tox_scale: float = 1.0
    pull_threshold: float = 4.0
    cooldown: int = 6
    min_half_spread: float = 0.5
    max_stale_steps: int = 50     # quote on last fair value for at most this long without a book
    defense: bool = True


class FixedSpreadMM:
    name = "fixed_spread"

    def __init__(self, half_spread: int = 2, size: int = 2) -> None:
        self.h, self.size = half_spread, size

    def quote(self, obs: Observation) -> Quotes:
        mid = obs.mid
        if mid is None:
            return Quotes.none()
        return Quotes(math.floor(mid - self.h), self.size, math.ceil(mid + self.h), self.size)


class AvellanedaMM:
    def __init__(self, cfg: MMConfig = MMConfig(), name: str | None = None) -> None:
        self.cfg = cfg
        self.name = name or ("avellaneda_defended" if cfg.defense else "avellaneda_naive")
        self.sigma2 = cfg.sigma2_init
        self.flow = 0.0
        self.markout = 0.0
        self.tox = 0.0
        self._prev_mid: float | None = None
        self._fair: float | None = None
        self._last_book_ts: int | None = None
        self._cooldown_until = -1
        self._pending: deque[tuple[int, int, int]] = deque()  # (due_ts, sign, price)

    # ---- state updates ---------------------------------------------------
    def _update_markouts(self, obs: Observation, mid: float | None) -> None:
        c = self.cfg
        for f in obs.my_fills:
            sign = 1 if f.taker_side is Side.SELL else -1  # we bought if the taker sold
            self._pending.append((obs.ts + c.markout_horizon, sign, f.price))
        resolved = False
        while self._pending and self._pending[0][0] <= obs.ts and mid is not None:
            _, sign, px = self._pending.popleft()
            self.markout = (1 - c.markout_alpha) * self.markout + c.markout_alpha * sign * (mid - px)
            resolved = True
        if not resolved:
            self.markout *= c.markout_decay

    def quote(self, obs: Observation) -> Quotes:
        c = self.cfg
        mid, micro = obs.mid, obs.microprice
        if mid is not None:
            if self._prev_mid is not None:
                d = mid - self._prev_mid
                self.sigma2 = (1 - c.sigma_alpha) * self.sigma2 + c.sigma_alpha * d * d
            self._prev_mid = mid
            self._last_book_ts = obs.ts

        signed = sum(int(f.taker_side) * f.qty for f in obs.tape)
        self.flow = (1 - c.flow_alpha) * self.flow + c.flow_alpha * signed
        self._update_markouts(obs, mid)

        if micro is not None:
            self._fair = micro + c.flow_lambda * self.flow
        stale = self._last_book_ts is None or obs.ts - self._last_book_ts > c.max_stale_steps
        if self._fair is None or stale:
            return Quotes.none()

        self.tox = max(0.0, -self.markout) / c.tox_scale if c.defense else 0.0
        if c.defense and self.tox >= c.pull_threshold:
            self._cooldown_until = obs.ts + c.cooldown
        if obs.ts < self._cooldown_until:
            return Quotes.none()

        q = obs.inventory
        reservation = self._fair - q * c.gamma * self.sigma2 * c.tau
        half = 0.5 * (c.gamma * self.sigma2 * c.tau + (2.0 / c.gamma) * math.log(1.0 + c.gamma / c.k))
        half = max(c.min_half_spread, half) + c.tox_beta * self.tox
        size = c.base_size
        if c.defense:
            size = max(1, round(c.base_size * max(0.0, 1.0 - self.tox / c.pull_threshold)))
        return Quotes(math.floor(reservation - half), size, math.ceil(reservation + half), size)


def make_defended(**kw) -> AvellanedaMM:
    return AvellanedaMM(replace(MMConfig(), defense=True, **kw))


def make_naive(**kw) -> AvellanedaMM:
    return AvellanedaMM(replace(MMConfig(), defense=False, **kw))
