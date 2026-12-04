"""Adversarial Market-Making Strategy and baseline comparators."""

from __future__ import annotations

import math

from amm.toxicity import ToxicityEstimator
from amm.types import AgentConfig, Fill, L2Snapshot, QuoteIntent, Trade


class AdversarialMarketMaker:
    """Avellaneda-Stoikov quoting engine fortified with VPIN, OFI, and markout defenses."""

    def __init__(self, config: AgentConfig | None = None) -> None:
        self.config = config or AgentConfig()
        self.toxicity = ToxicityEstimator(self.config)

    @property
    def agent_id(self) -> str:
        return self.config.agent_id

    def reset(self) -> None:
        self.toxicity.reset()

    def on_step(
        self,
        snapshot: L2Snapshot,
        recent_trades: tuple[Trade, ...],
        recent_fills: tuple[Fill, ...],
        inventory: int,
        equity_ticks: float,
        drawdown_ticks: float,
        cancel_to_trade_ratio: float,
    ) -> QuoteIntent:
        sig = self.toxicity.update(
            snapshot=snapshot,
            recent_trades=recent_trades,
            recent_fills=recent_fills,
            cancel_to_trade_ratio=cancel_to_trade_ratio,
        )

        ref_price = snapshot.microprice_ticks
        if ref_price is None:
            return QuoteIntent(
                bid_ticks=None,
                bid_qty=0,
                ask_ticks=None,
                ask_qty=0,
                reason="no_reference_price",
            )

        # Blend microprice toward raw mid under spoofing to avoid chasing fake top-level liquidity.
        mid = snapshot.mid_ticks or ref_price
        fair_anchor = mid + sig.spoof_dampening * (ref_price - mid)
        # Small directional reservation shift from net OFI (also spoof-dampened).
        fair_estimate = fair_anchor + 0.65 * sig.spoof_dampening * sig.ofi_ewma * sig.sigma_ticks

        # Non-linear inventory risk aversion near Q_max.
        inv_ratio = abs(inventory) / float(max(1, self.config.max_inventory))
        gamma_eff = self.config.gamma_base * (1.0 + self.config.inventory_risk_accel * (inv_ratio * inv_ratio))

        sigma_sq = sig.sigma_ticks * sig.sigma_ticks
        tau = self.config.horizon_steps

        # Avellaneda-Stoikov reservation price & base optimal half-spread.
        reservation_price = fair_estimate - inventory * gamma_eff * sigma_sq * tau
        kappa = max(0.35, self.config.kappa_default / (1.0 + 0.6 * sig.composite_toxicity))
        as_half_spread = 0.5 * gamma_eff * sigma_sq * tau + (1.0 / gamma_eff) * math.log(1.0 + gamma_eff / kappa)

        # Toxicity spread penalty + asymmetric defense against directional informed flow.
        toxicity_penalty = self.config.toxicity_spread_coeff * max(0.0, sig.composite_toxicity - 0.38)
        markout_penalty = 0.85 * sig.adverse_markout_ticks

        base_half_spread = max(
            self.config.min_half_spread_ticks,
            min(self.config.max_half_spread_ticks, as_half_spread + toxicity_penalty + markout_penalty),
        )

        # Asymmetric skew: if toxic flow is net buying (ofi_ewma > 0), protect ASK more than BID.
        dir_pressure = sig.ofi_ewma * sig.composite_toxicity
        ask_asym = self.config.asymmetry_coeff * max(0.0, dir_pressure) * sig.sigma_ticks
        bid_asym = self.config.asymmetry_coeff * max(0.0, -dir_pressure) * sig.sigma_ticks

        bid_half = min(self.config.max_half_spread_ticks * 1.5, base_half_spread + bid_asym)
        ask_half = min(self.config.max_half_spread_ticks * 1.5, base_half_spread + ask_asym)

        bid_ticks = max(1, int(math.floor(reservation_price - bid_half)))
        ask_ticks = max(bid_ticks + 1, int(math.ceil(reservation_price + ask_half)))

        # Dynamic size throttling under toxicity and inventory load.
        size_scale = 1.0
        reason = "normal"
        if sig.vpin >= self.config.vpin_halt_threshold:
            # Extreme toxicity circuit breaker: pull risk-increasing side, quote tiny inventory-unwinding size.
            reason = "vpin_circuit_breaker"
            if inventory > 0:
                return QuoteIntent(
                    bid_ticks=None,
                    bid_qty=0,
                    ask_ticks=ask_ticks,
                    ask_qty=min(self.config.base_order_qty, inventory),
                    reason=reason,
                    telemetry=self._telemetry(sig, reservation_price, bid_half, ask_half),
                )
            if inventory < 0:
                return QuoteIntent(
                    bid_ticks=bid_ticks,
                    bid_qty=min(self.config.base_order_qty, -inventory),
                    ask_ticks=None,
                    ask_qty=0,
                    reason=reason,
                    telemetry=self._telemetry(sig, reservation_price, bid_half, ask_half),
                )
            return QuoteIntent(
                bid_ticks=None,
                bid_qty=0,
                ask_ticks=None,
                ask_qty=0,
                reason=reason,
                telemetry=self._telemetry(sig, reservation_price, bid_half, ask_half),
            )
        elif sig.vpin >= self.config.vpin_defensive_threshold or sig.adverse_markout_ticks >= 1.5:
            size_scale = 0.5
            reason = "defensive_toxic_flow"

        long_scale = max(0.0, 1.0 - max(0, inventory) / float(self.config.max_inventory))
        short_scale = max(0.0, 1.0 - max(0, -inventory) / float(self.config.max_inventory))

        bid_qty = max(1, int(round(self.config.base_order_qty * size_scale * (0.35 + 0.65 * long_scale))))
        ask_qty = max(1, int(round(self.config.base_order_qty * size_scale * (0.35 + 0.65 * short_scale))))

        # Do not passively cross the opposing BBO and become an unintended aggressive taker.
        if snapshot.best_ask is not None and bid_ticks >= snapshot.best_ask:
            bid_ticks = max(1, snapshot.best_ask - 1)
        if snapshot.best_bid is not None and ask_ticks <= snapshot.best_bid:
            ask_ticks = snapshot.best_bid + 1
        if bid_ticks >= ask_ticks:
            ask_ticks = bid_ticks + 1

        return QuoteIntent(
            bid_ticks=bid_ticks,
            bid_qty=bid_qty,
            ask_ticks=ask_ticks,
            ask_qty=ask_qty,
            cancel_existing=True,
            reason=reason,
            telemetry=self._telemetry(sig, reservation_price, bid_half, ask_half),
        )

    @staticmethod
    def _telemetry(sig, reservation_price: float, bid_half: float, ask_half: float) -> dict[str, float]:
        return {
            "vpin": round(sig.vpin, 4),
            "sigma": round(sig.sigma_ticks, 4),
            "ofi": round(sig.ofi_ewma, 4),
            "adverse_markout": round(sig.adverse_markout_ticks, 4),
            "reservation_price": round(reservation_price, 2),
            "bid_half_spread": round(bid_half, 2),
            "ask_half_spread": round(ask_half, 2),
        }


class NaiveSymmetricMarketMaker:
    """Baseline fixed-spread MM without inventory skew or toxicity defense."""

    def __init__(self, agent_id: str = "naive_mm", half_spread_ticks: int = 2, order_qty: int = 4) -> None:
        self._agent_id = agent_id
        self.half_spread_ticks = half_spread_ticks
        self.order_qty = order_qty

    @property
    def agent_id(self) -> str:
        return self._agent_id

    def reset(self) -> None:
        pass

    def on_step(
        self,
        snapshot: L2Snapshot,
        recent_trades: tuple[Trade, ...],
        recent_fills: tuple[Fill, ...],
        inventory: int,
        equity_ticks: float,
        drawdown_ticks: float,
        cancel_to_trade_ratio: float,
    ) -> QuoteIntent:
        mid = snapshot.mid_ticks
        if mid is None:
            return QuoteIntent(bid_ticks=None, bid_qty=0, ask_ticks=None, ask_qty=0, reason="no_mid")
        bid_ticks = max(1, int(math.floor(mid - self.half_spread_ticks)))
        ask_ticks = max(bid_ticks + 1, int(math.ceil(mid + self.half_spread_ticks)))
        return QuoteIntent(
            bid_ticks=bid_ticks,
            bid_qty=self.order_qty,
            ask_ticks=ask_ticks,
            ask_qty=self.order_qty,
            reason="naive_fixed",
        )


class AvellanedaStoikovBaseline:
    """Pure Avellaneda-Stoikov baseline (inventory skew only, no toxicity/spoof defense)."""

    def __init__(self, config: AgentConfig | None = None) -> None:
        self.config = config or AgentConfig(agent_id="pure_as_mm")
        self._prev_mid: float | None = None
        self._sigma_sq: float = 1.0

    @property
    def agent_id(self) -> str:
        return self.config.agent_id

    def reset(self) -> None:
        self._prev_mid = None
        self._sigma_sq = 1.0

    def on_step(
        self,
        snapshot: L2Snapshot,
        recent_trades: tuple[Trade, ...],
        recent_fills: tuple[Fill, ...],
        inventory: int,
        equity_ticks: float,
        drawdown_ticks: float,
        cancel_to_trade_ratio: float,
    ) -> QuoteIntent:
        mid = snapshot.mid_ticks
        if mid is None:
            return QuoteIntent(bid_ticks=None, bid_qty=0, ask_ticks=None, ask_qty=0, reason="no_mid")

        if self._prev_mid is not None:
            ret = max(-25.0, min(25.0, mid - self._prev_mid))
            self._sigma_sq = 0.88 * self._sigma_sq + 0.12 * (ret * ret)
        self._prev_mid = mid

        gamma = self.config.gamma_base
        tau = self.config.horizon_steps
        reservation = mid - inventory * gamma * self._sigma_sq * tau
        half_spread = max(
            self.config.min_half_spread_ticks,
            0.5 * gamma * self._sigma_sq * tau + (1.0 / gamma) * math.log(1.0 + gamma / self.config.kappa_default),
        )
        bid_ticks = max(1, int(math.floor(reservation - half_spread)))
        ask_ticks = max(bid_ticks + 1, int(math.ceil(reservation + half_spread)))
        if snapshot.best_ask is not None and bid_ticks >= snapshot.best_ask:
            bid_ticks = max(1, snapshot.best_ask - 1)
        if snapshot.best_bid is not None and ask_ticks <= snapshot.best_bid:
            ask_ticks = snapshot.best_bid + 1
        if bid_ticks >= ask_ticks:
            ask_ticks = bid_ticks + 1
        return QuoteIntent(
            bid_ticks=bid_ticks,
            bid_qty=self.config.base_order_qty,
            ask_ticks=ask_ticks,
            ask_qty=self.config.base_order_qty,
            reason="pure_as",
        )
