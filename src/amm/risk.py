"""Pre-trade risk guard enforcing hard safety and mathematical invariants."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from amm.types import AgentConfig, QuoteIntent


@dataclass(slots=True)
class RiskAuditStats:
    """Counters for invariant guard interventions."""

    inventory_clamps: int = 0
    crossed_quote_fixes: int = 0
    collar_clamps: int = 0
    post_only_clamps: int = 0
    invalid_price_drops: int = 0
    kill_switch_activations: int = 0


def _sanitize_price(px: Any) -> int | None:
    """Accept only finite positive numeric prices, returning int ticks or None."""
    if px is None or isinstance(px, bool):
        return None
    if not isinstance(px, (int, float)):
        return None
    if not math.isfinite(px) or px < 1:
        return None
    return int(round(px))


def _sanitize_qty(qty: Any, max_qty: int) -> int:
    """Accept only finite numeric quantities, safely clamping non-finite or bad values to 0."""
    if qty is None or isinstance(qty, bool):
        return 0
    if not isinstance(qty, (int, float)):
        return 0
    if not math.isfinite(qty) or qty <= 0:
        return 0
    return min(int(qty), max_qty)


class RiskGuard:
    """Validates and sanitizes any QuoteIntent before orders enter the matching engine."""

    def __init__(self, config: AgentConfig) -> None:
        self.config = config
        self.stats = RiskAuditStats()
        self.kill_switch_tripped = False

    def reset(self) -> None:
        self.stats = RiskAuditStats()
        self.kill_switch_tripped = False

    def sanitize(
        self,
        intent: QuoteIntent,
        inventory: int,
        reference_mid_ticks: float,
        drawdown_ticks: float,
        best_bid: int | None = None,
        best_ask: int | None = None,
        resting_bid_qty: int = 0,
        resting_ask_qty: int = 0,
    ) -> QuoteIntent:
        """Enforce inventory bounds, finite prices, collars, post-only, non-crossed quotes, and drawdown halt."""
        raw_bid = intent.bid_ticks
        raw_ask = intent.ask_ticks
        bid_ticks = _sanitize_price(raw_bid)
        ask_ticks = _sanitize_price(raw_ask)
        if raw_bid is not None and bid_ticks is None:
            self.stats.invalid_price_drops += 1
        if raw_ask is not None and ask_ticks is None:
            self.stats.invalid_price_drops += 1

        bid_qty = _sanitize_qty(intent.bid_qty, self.config.max_order_qty)
        ask_qty = _sanitize_qty(intent.ask_qty, self.config.max_order_qty)
        cancel_existing = bool(intent.cancel_existing)
        reason = intent.reason

        if math.isfinite(drawdown_ticks) and drawdown_ticks >= self.config.max_drawdown_ticks:
            self.kill_switch_tripped = True

        if self.kill_switch_tripped:
            self.stats.kill_switch_activations += 1
            cancel_existing = True
            reason = "risk_kill_switch"
            # Sticky halt: drop all quotes cleanly or allow strictly inventory-reducing passive unwind.
            if inventory > 0 and ask_ticks is not None and ask_qty > 0:
                bid_ticks = None
                bid_qty = 0
                ask_qty = min(ask_qty, abs(inventory), self.config.max_order_qty)
            elif inventory < 0 and bid_ticks is not None and bid_qty > 0:
                ask_ticks = None
                ask_qty = 0
                bid_qty = min(bid_qty, abs(inventory), self.config.max_order_qty)
            else:
                return QuoteIntent(
                    bid_ticks=None,
                    bid_qty=0,
                    ask_ticks=None,
                    ask_qty=0,
                    cancel_existing=True,
                    reason=reason,
                    telemetry=intent.telemetry,
                )

        # Account for resting exposure if existing orders will not be cancelled first.
        open_bid = 0 if cancel_existing else max(0, resting_bid_qty)
        open_ask = 0 if cancel_existing else max(0, resting_ask_qty)
        if not cancel_existing and (
            inventory + open_bid > self.config.max_inventory
            or inventory - open_ask < -self.config.max_inventory
        ):
            cancel_existing = True
            open_bid = 0
            open_ask = 0

        # Hard inventory cap: fill of full quoted + resting size must never exceed [-Q_max, +Q_max].
        headroom_long = max(0, self.config.max_inventory - inventory - open_bid)
        headroom_short = max(0, self.config.max_inventory + inventory - open_ask)

        if bid_qty > headroom_long:
            bid_qty = headroom_long
            self.stats.inventory_clamps += 1
        if ask_qty > headroom_short:
            ask_qty = headroom_short
            self.stats.inventory_clamps += 1

        # Price collar around reference mid: reject extreme fat-finger prices.
        safe_mid = reference_mid_ticks if math.isfinite(reference_mid_ticks) and reference_mid_ticks >= 2 else 10_000.0
        mid_int = max(2, int(round(safe_mid)))
        min_price = max(1, mid_int - self.config.price_collar_ticks)
        max_price = mid_int + self.config.price_collar_ticks

        if bid_ticks is not None and not (min_price <= bid_ticks <= max_price):
            self.stats.collar_clamps += 1
            bid_ticks = None

        if ask_ticks is not None and not (min_price <= ask_ticks <= max_price):
            self.stats.collar_clamps += 1
            ask_ticks = None

        # Post-only enforcement against current best opposing touch.
        if bid_ticks is not None and best_ask is not None and bid_ticks >= best_ask:
            self.stats.post_only_clamps += 1
            bid_ticks = max(1, best_ask - 1) if best_ask > 1 else None

        if ask_ticks is not None and best_bid is not None and ask_ticks <= best_bid:
            self.stats.post_only_clamps += 1
            ask_ticks = best_bid + 1

        if bid_ticks is None or bid_qty == 0:
            bid_ticks = None
            bid_qty = 0
        if ask_ticks is None or ask_qty == 0:
            ask_ticks = None
            ask_qty = 0

        # Enforce strictly uncrossed two-sided quote: bid_ticks < ask_ticks.
        if bid_ticks is not None and ask_ticks is not None and bid_ticks >= ask_ticks:
            self.stats.crossed_quote_fixes += 1
            spread_center = (bid_ticks + ask_ticks) // 2
            cand_bid = max(1, spread_center)
            cand_ask = cand_bid + 1
            if best_ask is not None and cand_bid >= best_ask:
                cand_bid = None
            if best_bid is not None and cand_ask <= best_bid:
                cand_ask = best_bid + 1
            bid_ticks = cand_bid
            ask_ticks = cand_ask

        # Final collar check: post-only/uncross adjustments must never breach price collar.
        if bid_ticks is not None and not (min_price <= bid_ticks <= max_price):
            self.stats.collar_clamps += 1
            bid_ticks = None
        if ask_ticks is not None and not (min_price <= ask_ticks <= max_price):
            self.stats.collar_clamps += 1
            ask_ticks = None

        if bid_ticks is None or bid_qty == 0:
            bid_ticks = None
            bid_qty = 0
        if ask_ticks is None or ask_qty == 0:
            ask_ticks = None
            ask_qty = 0

        return QuoteIntent(
            bid_ticks=bid_ticks,
            bid_qty=bid_qty,
            ask_ticks=ask_ticks,
            ask_qty=ask_qty,
            cancel_existing=cancel_existing,
            reason=reason,
            telemetry=intent.telemetry,
        )
