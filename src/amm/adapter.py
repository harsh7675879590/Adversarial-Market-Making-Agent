"""Fail-safe boundary between an external tournament API and the quoting strategy."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from amm.risk import RiskGuard
from amm.types import (
    AgentConfig,
    Fill,
    L2Level,
    L2Snapshot,
    MarketMakerStrategy,
    QuoteIntent,
    Side,
    Trade,
)


@dataclass(frozen=True, slots=True)
class ParsedFeedTick:
    """Validated market observation extracted from an untrusted external feed payload."""

    snapshot: L2Snapshot
    recent_trades: tuple[Trade, ...]
    recent_fills: tuple[Fill, ...]
    inventory: int
    cash_ticks: float
    cancel_to_trade_ratio: float


class TournamentAdapter(ABC):
    """Abstract interface to implement when Yubi provides the live tournament transport."""

    @abstractmethod
    def poll(self) -> dict[str, Any] | None:
        """Return raw market payload dict or None on timeout/disconnect.

        Expected keys:
          - ts (int): monotonically non-decreasing tick/timestamp
          - best_bid (int | None), best_ask (int | None)
          - bid_size (int), ask_size (int)
          - inventory (int), cash (int | float)
          - Optional: bids (list[[px, qty]]), asks (list[[px, qty]]),
            last_trade_ticks (int | None), tick_size (float), lot_size (float),
            tape (list[Trade]), my_fills (list[Fill]), cancel_to_trade_ratio (float)
        """

    @abstractmethod
    def send_quotes(self, quotes: QuoteIntent) -> None:
        """Cancel/replace resting quotes. None bid/ask means cancel/pull that side."""


def _valid_int_price(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val > 0


def parse_observation(raw: dict[str, Any] | None, *, last_ts: int | None = None) -> ParsedFeedTick | None:
    """Strictly validate raw feed payloads. Returns None on malformed, crossed, or stale data."""
    if not isinstance(raw, dict):
        return None
    try:
        ts = raw["ts"]
        if not isinstance(ts, int) or isinstance(ts, bool) or ts < 0:
            return None
        if last_ts is not None and ts < last_ts:
            return None

        bb = raw.get("best_bid")
        ba = raw.get("best_ask")
        if bb is not None and not _valid_int_price(bb):
            return None
        if ba is not None and not _valid_int_price(ba):
            return None
        if bb is not None and ba is not None and bb >= ba:
            return None

        inv = raw["inventory"]
        if not isinstance(inv, int) or isinstance(inv, bool):
            return None

        bid_size = int(raw.get("bid_size", 0))
        ask_size = int(raw.get("ask_size", 0))
        if bid_size < 0 or ask_size < 0:
            return None

        bids_raw = raw.get("bids")
        asks_raw = raw.get("asks")
        bids = (
            tuple(L2Level(int(p), int(q), 1) for p, q in bids_raw)
            if bids_raw is not None
            else ((L2Level(bb, bid_size, 1),) if bb is not None else ())
        )
        asks = (
            tuple(L2Level(int(p), int(q), 1) for p, q in asks_raw)
            if asks_raw is not None
            else ((L2Level(ba, ask_size, 1),) if ba is not None else ())
        )

        last_trade = raw.get("last_trade_ticks")
        if last_trade is not None and not _valid_int_price(last_trade):
            return None

        snapshot = L2Snapshot(
            timestamp=ts,
            bids=bids,
            asks=asks,
            last_trade_ticks=last_trade,
            tick_size=float(raw.get("tick_size", 0.01)),
            lot_size=float(raw.get("lot_size", 1.0)),
        )

        tape_items = tuple(_coerce_trade(t, ts) for t in raw.get("tape", ()))
        fill_items = tuple(_coerce_fill(f, ts) for f in raw.get("my_fills", ()))
        cash = float(raw.get("cash", 0.0))
        c2t = max(0.0, float(raw.get("cancel_to_trade_ratio", 0.0)))

        return ParsedFeedTick(
            snapshot=snapshot,
            recent_trades=tape_items,
            recent_fills=fill_items,
            inventory=inv,
            cash_ticks=cash,
            cancel_to_trade_ratio=c2t,
        )
    except (KeyError, TypeError, ValueError):
        return None


def _coerce_trade(item: Any, default_ts: int) -> Trade:
    if isinstance(item, Trade):
        return item
    side_val = item["side"]
    side = side_val if isinstance(side_val, Side) else Side(str(side_val).upper())
    return Trade(
        trade_id=int(item.get("trade_id", 0)),
        timestamp=int(item.get("ts", default_ts)),
        price_ticks=int(item["price_ticks"]),
        qty=int(item["qty"]),
        aggressor_side=side,
        maker_id=str(item.get("maker_id", "")),
        taker_id=str(item.get("taker_id", "")),
        maker_order_id=int(item.get("maker_order_id", 0)),
        taker_order_id=int(item.get("taker_order_id", 0)),
    )


def _coerce_fill(item: Any, default_ts: int) -> Fill:
    if isinstance(item, Fill):
        return item
    side_val = item["side"]
    side = side_val if isinstance(side_val, Side) else Side(str(side_val).upper())
    return Fill(
        timestamp=int(item.get("ts", default_ts)),
        order_id=int(item.get("order_id", 0)),
        side=side,
        price_ticks=int(item["price_ticks"]),
        qty=int(item["qty"]),
        is_maker=bool(item.get("is_maker", True)),
        fee_ticks=float(item.get("fee_ticks", 0.0)),
    )


class AgentRunner:
    """Fail-safe execution loop wrapping feed validation, strategy quoting, and RiskGuard."""

    def __init__(
        self,
        adapter: TournamentAdapter,
        strategy: MarketMakerStrategy,
        config: AgentConfig | None = None,
    ) -> None:
        self.adapter = adapter
        self.strategy = strategy
        self.config = config or AgentConfig(agent_id=strategy.agent_id)
        self.guard = RiskGuard(self.config)
        self.bad_ticks: int = 0
        self._last_ts: int | None = None
        self._last_mid: float | None = None
        self._peak_equity: float = 0.0

    def step(self) -> QuoteIntent:
        """Poll one tick, validate strictly, pull quotes on bad data, else quote safely."""
        parsed = parse_observation(self.adapter.poll(), last_ts=self._last_ts)
        if parsed is None:
            self.bad_ticks += 1
            pull = QuoteIntent(
                bid_ticks=None,
                bid_qty=0,
                ask_ticks=None,
                ask_qty=0,
                cancel_existing=True,
                reason="bad_or_stale_feed",
            )
            self.adapter.send_quotes(pull)
            return pull

        self.bad_ticks = 0
        self._last_ts = parsed.snapshot.timestamp
        mid = parsed.snapshot.mid_ticks if parsed.snapshot.mid_ticks is not None else self._last_mid
        self._last_mid = mid
        ref_mid = mid if mid is not None else 10_000.0

        equity = parsed.cash_ticks + parsed.inventory * ref_mid
        self._peak_equity = max(self._peak_equity, equity)
        drawdown = max(0.0, self._peak_equity - equity)

        raw_intent = self.strategy.on_step(
            snapshot=parsed.snapshot,
            recent_trades=parsed.recent_trades,
            recent_fills=parsed.recent_fills,
            inventory=parsed.inventory,
            equity_ticks=equity,
            drawdown_ticks=drawdown,
            cancel_to_trade_ratio=parsed.cancel_to_trade_ratio,
        )
        safe_intent = self.guard.sanitize(
            raw_intent,
            inventory=parsed.inventory,
            reference_mid_ticks=ref_mid,
            drawdown_ticks=drawdown,
            best_bid=parsed.snapshot.best_bid,
            best_ask=parsed.snapshot.best_ask,
        )
        self.adapter.send_quotes(safe_intent)
        return safe_intent
