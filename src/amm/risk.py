"""Pre-trade risk guard enforcing hard safety and mathematical invariants."""

from __future__ import annotations

from dataclasses import dataclass

from amm.types import AgentConfig, QuoteIntent


@dataclass(slots=True)
class RiskAuditStats:
    """Counters for invariant guard interventions."""

    inventory_clamps: int = 0
    crossed_quote_fixes: int = 0
    collar_clamps: int = 0
    kill_switch_activations: int = 0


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
    ) -> QuoteIntent:
        """Enforce inventory bounds, non-crossed quotes, price collars, and drawdown halt."""
        bid_ticks = intent.bid_ticks
        ask_ticks = intent.ask_ticks
        bid_qty = max(0, min(intent.bid_qty, self.config.max_order_qty))
        ask_qty = max(0, min(intent.ask_qty, self.config.max_order_qty))
        reason = intent.reason

        if drawdown_ticks >= self.config.max_drawdown_ticks:
            self.kill_switch_tripped = True

        if self.kill_switch_tripped:
            self.stats.kill_switch_activations += 1
            reason = "risk_kill_switch"
            # Only allow inventory-reducing passive quotes; block risk-increasing side.
            if inventory > 0:
                bid_ticks = None
                bid_qty = 0
                ask_qty = min(ask_qty or self.config.base_order_qty, abs(inventory), self.config.max_order_qty)
            elif inventory < 0:
                ask_ticks = None
                ask_qty = 0
                bid_qty = min(bid_qty or self.config.base_order_qty, abs(inventory), self.config.max_order_qty)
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

        # Hard inventory cap: fill of full quoted size must never exceed [-Q_max, +Q_max].
        headroom_long = max(0, self.config.max_inventory - inventory)
        headroom_short = max(0, self.config.max_inventory + inventory)

        if bid_qty > headroom_long:
            bid_qty = headroom_long
            self.stats.inventory_clamps += 1
        if ask_qty > headroom_short:
            ask_qty = headroom_short
            self.stats.inventory_clamps += 1

        if bid_qty == 0:
            bid_ticks = None
        if ask_qty == 0:
            ask_ticks = None

        # Price collar and tick floor (>= 1 tick).
        mid_int = max(2, int(round(reference_mid_ticks)))
        min_price = max(1, mid_int - self.config.price_collar_ticks)
        max_price = mid_int + self.config.price_collar_ticks

        if bid_ticks is not None:
            clamped_bid = max(min_price, min(max_price - 1, bid_ticks))
            if clamped_bid != bid_ticks:
                self.stats.collar_clamps += 1
            bid_ticks = clamped_bid

        if ask_ticks is not None:
            clamped_ask = max(min_price + 1, min(max_price, ask_ticks))
            if clamped_ask != ask_ticks:
                self.stats.collar_clamps += 1
            ask_ticks = clamped_ask

        # Enforce strictly uncrossed two-sided quote: bid_ticks < ask_ticks.
        if bid_ticks is not None and ask_ticks is not None and bid_ticks >= ask_ticks:
            self.stats.crossed_quote_fixes += 1
            spread_center = (bid_ticks + ask_ticks) // 2
            bid_ticks = max(1, spread_center)
            ask_ticks = bid_ticks + 1

        return QuoteIntent(
            bid_ticks=bid_ticks,
            bid_qty=bid_qty,
            ask_ticks=ask_ticks,
            ask_qty=ask_qty,
            cancel_existing=intent.cancel_existing,
            reason=reason,
            telemetry=intent.telemetry,
        )
