"""Real-time order-flow toxicity, adverse selection, and volatility estimators."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

from amm.types import AgentConfig, Fill, L2Snapshot, Side, Trade


@dataclass(frozen=True, slots=True)
class ToxicitySignals:
    """Observable microstructure risk telemetry computed strictly from market history."""

    sigma_ticks: float
    ofi_ewma: float
    vpin: float
    adverse_markout_ticks: float
    spoof_dampening: float
    composite_toxicity: float


@dataclass(slots=True)
class _PendingMarkout:
    due_timestamp: int
    side: Side
    price_ticks: int
    qty: int


class ToxicityEstimator:
    """Estimates realized volatility, OFI, VPIN, post-fill markout, and spoof pressure."""

    def __init__(self, config: AgentConfig) -> None:
        self.config = config
        self.reset()

    def reset(self) -> None:
        self._prev_mid: float | None = None
        self._prev_bid: int | None = None
        self._prev_ask: int | None = None
        self._prev_bid_qty: int = 0
        self._prev_ask_qty: int = 0

        self._sigma_sq: float = 1.0
        self._ofi_ewma: float = 0.0

        self._bucket_buy: int = 0
        self._bucket_sell: int = 0
        self._bucket_imbalances: deque[float] = deque(maxlen=self.config.vpin_window_buckets)

        self._pending_markouts: deque[_PendingMarkout] = deque(maxlen=4096)
        self._adverse_markout_ewma: float = 0.0

    def update(
        self,
        snapshot: L2Snapshot,
        recent_trades: tuple[Trade, ...],
        recent_fills: tuple[Fill, ...],
        cancel_to_trade_ratio: float,
    ) -> ToxicitySignals:
        """Advance estimators by one decision step using only observable market state."""
        mid = snapshot.mid_ticks
        if mid is not None:
            if self._prev_mid is not None:
                ret = mid - self._prev_mid
                # Guard EWMA against artificial jumps when one side temporarily empties.
                bounded_ret = max(-25.0, min(25.0, ret))
                alpha_v = self.config.vol_ewma_alpha
                self._sigma_sq = (1.0 - alpha_v) * self._sigma_sq + alpha_v * (bounded_ret * bounded_ret)
            self._prev_mid = mid

            while self._pending_markouts and self._pending_markouts[0].due_timestamp <= snapshot.timestamp:
                pm = self._pending_markouts.popleft()
                # Positive markout means price moved favorably after our fill; negative = adverse selection.
                markout = pm.side.sign * (mid - pm.price_ticks)
                adverse_loss = max(0.0, -markout)
                alpha_m = self.config.markout_ewma_alpha
                self._adverse_markout_ewma = (1.0 - alpha_m) * self._adverse_markout_ewma + alpha_m * adverse_loss

        for fill in recent_fills:
            if fill.is_maker:
                self._pending_markouts.append(
                    _PendingMarkout(
                        due_timestamp=fill.timestamp + self.config.markout_horizon,
                        side=fill.side,
                        price_ticks=fill.price_ticks,
                        qty=fill.qty,
                    )
                )

        # Compute L1 book-change + aggressive trade OFI.
        raw_ofi = self._compute_l1_ofi(snapshot)
        trade_imb = 0.0
        total_vol = 0
        for trade in recent_trades:
            signed_qty = trade.aggressor_side.sign * trade.qty
            trade_imb += signed_qty
            total_vol += trade.qty
            self._ingest_vpin_trade(trade.aggressor_side, trade.qty)

        combined_flow = raw_ofi + 1.5 * trade_imb
        norm_denom = max(10.0, float(snapshot.best_bid_qty + snapshot.best_ask_qty + total_vol))
        normalized_ofi = max(-1.0, min(1.0, combined_flow / norm_denom))
        alpha_o = self.config.ofi_ewma_alpha
        self._ofi_ewma = (1.0 - alpha_o) * self._ofi_ewma + alpha_o * normalized_ofi

        vpin = self._current_vpin()
        safe_c2t = cancel_to_trade_ratio if math.isfinite(cancel_to_trade_ratio) and cancel_to_trade_ratio >= 0 else 0.0
        spoof_excess = max(0.0, safe_c2t - self.config.spoof_cancel_ratio_threshold)
        spoof_dampening = 1.0 / (1.0 + 0.35 * spoof_excess)

        # Composite toxicity score in [0, 1+] combining VPIN and realized adverse markout.
        markout_component = min(1.0, self._adverse_markout_ewma / 4.0)
        composite_toxicity = min(1.5, 0.65 * vpin + 0.35 * markout_component)

        return ToxicitySignals(
            sigma_ticks=max(0.25, self._sigma_sq ** 0.5),
            ofi_ewma=self._ofi_ewma,
            vpin=vpin,
            adverse_markout_ticks=self._adverse_markout_ewma,
            spoof_dampening=spoof_dampening,
            composite_toxicity=composite_toxicity,
        )

    def _compute_l1_ofi(self, snapshot: L2Snapshot) -> float:
        bb = snapshot.best_bid
        ba = snapshot.best_ask
        bq = snapshot.best_bid_qty
        aq = snapshot.best_ask_qty

        ofi = 0.0
        if bb is not None and self._prev_bid is not None:
            if bb > self._prev_bid:
                ofi += bq
            elif bb == self._prev_bid:
                ofi += bq - self._prev_bid_qty
            else:
                ofi -= self._prev_bid_qty

        if ba is not None and self._prev_ask is not None:
            if ba < self._prev_ask:
                ofi -= aq
            elif ba == self._prev_ask:
                ofi -= aq - self._prev_ask_qty
            else:
                ofi += self._prev_ask_qty

        self._prev_bid = bb
        self._prev_ask = ba
        self._prev_bid_qty = bq
        self._prev_ask_qty = aq
        return ofi

    def _ingest_vpin_trade(self, aggressor_side: Side, qty: int) -> None:
        if qty <= 0:
            return
        bucket_cap = self.config.vpin_bucket_volume
        remaining = qty
        filled = self._bucket_buy + self._bucket_sell

        # Complete the active partial bucket first.
        if filled > 0:
            take = min(remaining, bucket_cap - filled)
            if aggressor_side is Side.BID:
                self._bucket_buy += take
            else:
                self._bucket_sell += take
            remaining -= take
            if self._bucket_buy + self._bucket_sell >= bucket_cap:
                imbalance = abs(self._bucket_buy - self._bucket_sell) / float(bucket_cap)
                self._bucket_imbalances.append(imbalance)
                self._bucket_buy = 0
                self._bucket_sell = 0

        # O(1) handling for arbitrary full-bucket bursts (prevents CPU DoS on huge qty).
        if remaining >= bucket_cap:
            full_buckets = remaining // bucket_cap
            remaining %= bucket_cap
            repeat = min(full_buckets, self.config.vpin_window_buckets)
            self._bucket_imbalances.extend([1.0] * repeat)

        if remaining > 0:
            if aggressor_side is Side.BID:
                self._bucket_buy += remaining
            else:
                self._bucket_sell += remaining

    def _current_vpin(self) -> float:
        if not self._bucket_imbalances:
            # Partial bucket soft prior before first full bucket completes.
            partial_total = self._bucket_buy + self._bucket_sell
            if partial_total == 0:
                return 0.0
            return 0.5 * abs(self._bucket_buy - self._bucket_sell) / float(self.config.vpin_bucket_volume)
        return sum(self._bucket_imbalances) / len(self._bucket_imbalances)
