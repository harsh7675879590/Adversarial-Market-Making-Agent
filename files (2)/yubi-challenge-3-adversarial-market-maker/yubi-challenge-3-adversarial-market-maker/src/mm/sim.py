"""Seeded, deterministic market simulation. Supports several contestants quoting head-to-head."""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Callable

from .book import OrderBook
from .flow import InformedTrader, MomentumTrader, NoiseTrader, RivalMM
from .ledger import Ledger
from .risk import RiskGuard, RiskLimits
from .types import Fill, Observation, Quotes, Side


@dataclass(frozen=True)
class MarketConfig:
    steps: int = 3000
    start: float = 10_000.0
    sigma: tuple[float, float] = (0.3, 1.0)   # per-step vol (ticks) in calm / volatile regime
    regime_switch: float = 0.01
    jump_prob: float = 0.004
    jump_sd: float = 5.0
    noise_rate: float = 0.7
    informed_rate: float = 0.35
    momentum_rate: float = 0.25
    informed_edge: float = 1.0
    informed_size: int = 4


SCENARIOS: dict[str, MarketConfig] = {
    "mixed":    MarketConfig(),
    "calm":     MarketConfig(sigma=(0.2, 0.2), jump_prob=0.0, informed_rate=0.0, momentum_rate=0.0),
    "toxic":    MarketConfig(informed_rate=1.0, informed_edge=0.5, informed_size=6, jump_prob=0.02, jump_sd=6.0),
    "volatile": MarketConfig(sigma=(1.0, 2.0), regime_switch=0.02, jump_prob=0.01, jump_sd=8.0),
}


def default_agents(cfg: MarketConfig) -> list:
    return [
        NoiseTrader(rate=cfg.noise_rate),
        InformedTrader(rate=cfg.informed_rate, edge=cfg.informed_edge, size=cfg.informed_size),
        MomentumTrader(rate=cfg.momentum_rate),
        RivalMM("rival_tight", half_spread=1, size=3, lag=1),
        RivalMM("rival_wide", half_spread=3, size=5, lag=2),
    ]


class Market:
    def __init__(self, cfg: MarketConfig, seed: int, agents: list) -> None:
        self.cfg, self.rng, self.agents = cfg, random.Random(seed), agents
        self.frng = random.Random(seed * 7919 + 1)  # separate stream: same price path for every contestant
        self.book, self.ledger = OrderBook(), Ledger()
        self.v = cfg.start
        self.v_hist = [cfg.start]
        self.regime = 0
        self.ts = 0
        self.step_fills: list[Fill] = []
        self.fills: list[Fill] = []

    def advance(self) -> None:
        c = self.cfg
        if self.frng.random() < c.regime_switch:
            self.regime ^= 1
        self.v += self.frng.gauss(0.0, c.sigma[self.regime])
        if self.frng.random() < c.jump_prob:
            self.v += self.frng.gauss(0.0, c.jump_sd)
        self.v_hist.append(self.v)

    def submit(self, owner: str, side: Side, price: int, qty: int, ioc: bool = False):
        oid, fills = self.book.submit(owner, side, price, qty, self.ts, ioc)
        for f in fills:
            self.ledger.apply(f)
        self.step_fills.extend(fills)
        self.fills.extend(fills)
        return oid, fills

    def observe(self, owner: str) -> Observation:
        bb, ba = self.book.best_bid(), self.book.best_ask()
        mine = tuple(f for f in self.step_fills if owner in (f.maker, f.taker))
        return Observation(
            ts=self.ts, best_bid=bb, best_ask=ba,
            bid_size=self.book.level_qty(Side.BUY, bb) if bb is not None else 0,
            ask_size=self.book.level_qty(Side.SELL, ba) if ba is not None else 0,
            tape=tuple(self.step_fills), my_fills=mine,
            inventory=self.ledger.inv[owner], cash=self.ledger.cash[owner],
        )


@dataclass
class ContestantResult:
    name: str
    equity: list[float] = field(default_factory=list)
    inventory: list[int] = field(default_factory=list)
    fills: list[Fill] = field(default_factory=list)
    decision_ns: list[int] = field(default_factory=list)
    halted: bool = False
    corrected_quotes: int = 0


@dataclass
class EpisodeResult:
    contestants: dict[str, ContestantResult]
    mids: list[float]
    fundamental: list[float]
    zero_sum: bool


def run_episode(contestants: dict[str, Callable], cfg: MarketConfig = MarketConfig(), seed: int = 0,
                limits: RiskLimits = RiskLimits(), check: bool = False) -> EpisodeResult:
    """contestants: {owner_name: strategy_factory}. Each gets its own RiskGuard."""
    market = Market(cfg, seed, default_agents(cfg))
    strats = {n: f() for n, f in contestants.items()}
    guards = {n: RiskGuard(limits) for n in strats}
    res = {n: ContestantResult(n) for n in strats}
    mids: list[float] = []
    last_mid = cfg.start

    for t in range(cfg.steps):
        market.ts = t
        market.advance()
        market.step_fills = []
        order = list(market.agents)
        market.rng.shuffle(order)
        for a in order:
            a.act(market)

        names = list(strats)
        market.rng.shuffle(names)
        for n in names:
            market.book.cancel_all(n)
            obs = market.observe(n)
            mid = obs.mid if obs.mid is not None else last_mid
            equity = market.ledger.cash[n] + market.ledger.inv[n] * mid
            t0 = time.perf_counter_ns()
            q = strats[n].quote(obs)
            q = guards[n].apply(q, obs.inventory, obs.best_bid, obs.best_ask, equity)
            res[n].decision_ns.append(time.perf_counter_ns() - t0)
            res[n].fills.extend(obs.my_fills)
            if q.bid_px is not None and q.bid_qty > 0:
                market.submit(n, Side.BUY, q.bid_px, q.bid_qty)
            if q.ask_px is not None and q.ask_qty > 0:
                market.submit(n, Side.SELL, q.ask_px, q.ask_qty)

        bb, ba = market.book.best_bid(), market.book.best_ask()
        last_mid = (bb + ba) / 2 if bb is not None and ba is not None else last_mid
        mids.append(last_mid)
        for n in strats:
            res[n].equity.append(market.ledger.cash[n] + market.ledger.inv[n] * last_mid)
            res[n].inventory.append(market.ledger.inv[n])
            if check:
                assert abs(market.ledger.inv[n]) <= limits.max_inv, f"{n} breached inventory cap"
        if check:
            market.book.check_invariants()

    for n in strats:
        res[n].halted = guards[n].halted
        res[n].corrected_quotes = guards[n].violations_blocked
    return EpisodeResult(res, mids, market.v_hist, market.ledger.is_zero_sum())
