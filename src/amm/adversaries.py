"""Adversarial order-flow ecosystem, latent fundamental process, and regime configs."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from amm.lob import LimitOrderBook
from amm.types import OrderType, Side


@dataclass(frozen=True, slots=True)
class RegimeConfig:
    """Parameters governing market microstructure and adversarial intensity."""

    name: str
    steps: int = 1200
    base_vol_ticks: float = 0.75
    jump_prob: float = 0.015
    jump_std_ticks: float = 6.0
    drift_regime_prob: float = 0.0
    drift_magnitude_ticks: float = 0.45
    noise_arrival_rate: float = 1.35
    noise_qty_max: int = 4
    informed_prob: float = 0.30
    informed_threshold_ticks: float = 1.5
    informed_qty_max: int = 6
    cascade_prob: float = 0.04
    cascade_burst_len: int = 5
    cascade_qty: int = 5
    spoof_prob: float = 0.05
    spoof_qty: int = 18

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("RegimeConfig name must be non-empty")
        if self.steps <= 0:
            raise ValueError(f"steps must be > 0, got {self.steps}")
        if self.base_vol_ticks < 0 or self.jump_std_ticks < 0:
            raise ValueError("Volatility parameters must be >= 0")
        if not (0.0 <= self.jump_prob <= 1.0 and 0.0 <= self.informed_prob <= 1.0 and 0.0 <= self.spoof_prob <= 1.0):
            raise ValueError("Probabilities must be in [0, 1]")
        if self.noise_qty_max < 1 or self.informed_qty_max < 1:
            raise ValueError("Max order quantities must be >= 1")


PRESET_REGIMES: dict[str, RegimeConfig] = {
    "benign": RegimeConfig(
        name="benign",
        steps=1200,
        base_vol_ticks=0.55,
        jump_prob=0.004,
        jump_std_ticks=3.0,
        noise_arrival_rate=1.6,
        informed_prob=0.10,
        cascade_prob=0.0,
        spoof_prob=0.0,
    ),
    "toxic_informed": RegimeConfig(
        name="toxic_informed",
        steps=1200,
        base_vol_ticks=0.95,
        jump_prob=0.030,
        jump_std_ticks=7.5,
        drift_regime_prob=0.25,
        drift_magnitude_ticks=0.55,
        noise_arrival_rate=1.2,
        informed_prob=0.62,
        informed_threshold_ticks=1.0,
        informed_qty_max=8,
        cascade_prob=0.05,
        spoof_prob=0.04,
    ),
    "flash_crash": RegimeConfig(
        name="flash_crash",
        steps=1200,
        base_vol_ticks=1.45,
        jump_prob=0.045,
        jump_std_ticks=10.5,
        drift_regime_prob=0.35,
        drift_magnitude_ticks=0.75,
        noise_arrival_rate=1.1,
        informed_prob=0.50,
        informed_threshold_ticks=1.2,
        cascade_prob=0.12,
        cascade_burst_len=7,
        cascade_qty=7,
        spoof_prob=0.08,
    ),
    "spoofing": RegimeConfig(
        name="spoofing",
        steps=1200,
        base_vol_ticks=0.80,
        jump_prob=0.015,
        jump_std_ticks=5.0,
        noise_arrival_rate=1.35,
        informed_prob=0.38,
        cascade_prob=0.03,
        spoof_prob=0.45,
        spoof_qty=24,
    ),
}


class AdversarialFlowEngine:
    """Generates latent fair value and diverse opposing order-flow agents."""

    def __init__(self, regime: RegimeConfig, seed: int, initial_mid_ticks: int = 10_000) -> None:
        self.regime = regime
        self.rng = np.random.default_rng(seed)
        self.fundamental_ticks: float = float(initial_mid_ticks)
        self._drift_dir: int = 0
        self._drift_remaining: int = 0
        self._cascade_dir: int = 0
        self._cascade_remaining: int = 0
        self._spoof_order_ids: list[int] = []
        self._spoof_side: Side | None = None

    def set_regime(self, regime: RegimeConfig) -> None:
        """Transition to a new market microstructure regime mid-episode."""
        self.regime = regime

    def step_fundamental(self) -> float:
        """Advance latent fundamental price with diffusion, jumps, and toxic drift."""
        if self._drift_remaining <= 0 and self.rng.random() < self.regime.drift_regime_prob:
            self._drift_dir = int(self.rng.choice([-1, 1]))
            self._drift_remaining = int(self.rng.integers(10, 30))

        drift = 0.0
        if self._drift_remaining > 0:
            drift = self._drift_dir * self.regime.drift_magnitude_ticks
            self._drift_remaining -= 1

        diffusion = float(self.rng.normal(0.0, self.regime.base_vol_ticks))
        jump = 0.0
        if self.rng.random() < self.regime.jump_prob:
            jump = float(self.rng.normal(0.0, self.regime.jump_std_ticks))

        self.fundamental_ticks = max(100.0, self.fundamental_ticks + drift + diffusion + jump)
        return self.fundamental_ticks

    def replenish_outer_liquidity(self, lob: LimitOrderBook, timestamp: int) -> None:
        """Keep outer depth populated around fundamental so book never becomes permanently empty."""
        lob.cancel_agent_orders("anchor_lp")
        fv = int(round(self.fundamental_ticks))
        for offset in (6, 10, 16):
            bid_p = max(1, fv - offset)
            ask_p = fv + offset
            # Avoid crossing existing BBO when placing passive outer anchor liquidity.
            ba = lob.best_ask()
            bb = lob.best_bid()
            if ba is None or bid_p < ba:
                lob.submit_order("anchor_lp", Side.BID, 12, bid_p, timestamp, OrderType.LIMIT)
            if bb is None or ask_p > bb:
                lob.submit_order("anchor_lp", Side.ASK, 12, ask_p, timestamp, OrderType.LIMIT)

    def step_adversaries(self, lob: LimitOrderBook, timestamp: int) -> list:
        """Execute spoofing, noise, informed sniping, and cascade sweeps on the LOB."""
        all_trades = []

        # 1. Cancel prior step's spoof orders immediately (mimics quote-stuffing flicker).
        for oid in self._spoof_order_ids:
            lob.cancel_order(oid)
        self._spoof_order_ids.clear()

        # If a spoof was active on one side last step, occasionally hit the opposite side.
        if self._spoof_side is not None and self.rng.random() < 0.35:
            hit_side = self._spoof_side.opposite
            _, tr, _ = lob.submit_order(
                "spoofer",
                hit_side,
                int(self.rng.integers(2, 5)),
                0,
                timestamp,
                OrderType.MARKET,
            )
            all_trades.extend(tr)
            self._spoof_side = None

        # 2. Noise liquidity takers (uninformed two-sided flow).
        n_noise = int(self.rng.poisson(self.regime.noise_arrival_rate))
        for _ in range(n_noise):
            side = Side.BID if self.rng.random() < 0.5 else Side.ASK
            qty = int(self.rng.integers(1, self.regime.noise_qty_max + 1))
            _, tr, _ = lob.submit_order("noise_taker", side, qty, 0, timestamp, OrderType.MARKET)
            all_trades.extend(tr)

        # 3. Informed / toxic snipers exploit stale quotes vs latent fundamental V_t.
        if self.rng.random() < self.regime.informed_prob:
            bb = lob.best_bid()
            ba = lob.best_ask()
            fv = self.fundamental_ticks
            thresh = self.regime.informed_threshold_ticks

            if ba is not None and fv - ba >= thresh:
                qty = int(self.rng.integers(2, self.regime.informed_qty_max + 1))
                limit_p = int(round(fv))
                _, tr, _ = lob.submit_order(
                    "informed_sniper", Side.BID, qty, limit_p, timestamp, OrderType.IOC
                )
                all_trades.extend(tr)
            elif bb is not None and bb - fv >= thresh:
                qty = int(self.rng.integers(2, self.regime.informed_qty_max + 1))
                limit_p = max(1, int(round(fv)))
                _, tr, _ = lob.submit_order(
                    "informed_sniper", Side.ASK, qty, limit_p, timestamp, OrderType.IOC
                )
                all_trades.extend(tr)

        # 4. Momentum / cascade sweeper bursts.
        if self._cascade_remaining <= 0 and self.rng.random() < self.regime.cascade_prob:
            self._cascade_dir = (
                self._drift_dir if self._drift_dir != 0 else (1 if self.rng.random() < 0.5 else -1)
            )
            self._cascade_remaining = self.regime.cascade_burst_len

        if self._cascade_remaining > 0:
            side = Side.BID if self._cascade_dir > 0 else Side.ASK
            _, tr, _ = lob.submit_order(
                "cascade_sweeper",
                side,
                self.regime.cascade_qty,
                0,
                timestamp,
                OrderType.MARKET,
            )
            all_trades.extend(tr)
            self._cascade_remaining -= 1

        # 5. Place fleeting spoof orders just behind/at BBO to bait naive microprice models.
        if self.rng.random() < self.regime.spoof_prob:
            bb = lob.best_bid()
            ba = lob.best_ask()
            spoof_side = Side.BID if self.rng.random() < 0.5 else Side.ASK
            if spoof_side is Side.BID and bb is not None and ba is not None:
                spoof_p = min(ba - 1, bb + 1) if ba - bb > 1 else bb
                oid, tr, _ = lob.submit_order(
                    "spoofer", Side.BID, self.regime.spoof_qty, max(1, spoof_p), timestamp, OrderType.LIMIT
                )
                all_trades.extend(tr)
                self._spoof_order_ids.append(oid)
                self._spoof_side = Side.BID
            elif spoof_side is Side.ASK and bb is not None and ba is not None:
                spoof_p = max(bb + 1, ba - 1) if ba - bb > 1 else ba
                oid, tr, _ = lob.submit_order(
                    "spoofer", Side.ASK, self.regime.spoof_qty, spoof_p, timestamp, OrderType.LIMIT
                )
                all_trades.extend(tr)
                self._spoof_order_ids.append(oid)
                self._spoof_side = Side.ASK

        return all_trades


def make_out_of_sample_regime(seed: int, steps: int = 1500) -> RegimeConfig:
    """Synthesize an unseen randomized stress-test regime outside preset calibration."""
    rng = np.random.default_rng(seed)
    return RegimeConfig(
        name=f"oos_stress_{seed}",
        steps=steps,
        base_vol_ticks=float(rng.uniform(0.65, 1.35)),
        jump_prob=float(rng.uniform(0.015, 0.045)),
        jump_std_ticks=float(rng.uniform(5.0, 9.5)),
        drift_regime_prob=float(rng.uniform(0.15, 0.35)),
        drift_magnitude_ticks=float(rng.uniform(0.35, 0.70)),
        noise_arrival_rate=float(rng.uniform(1.0, 1.6)),
        informed_prob=float(rng.uniform(0.35, 0.60)),
        informed_threshold_ticks=float(rng.uniform(1.0, 1.6)),
        cascade_prob=float(rng.uniform(0.03, 0.10)),
        spoof_prob=float(rng.uniform(0.10, 0.35)),
    )
