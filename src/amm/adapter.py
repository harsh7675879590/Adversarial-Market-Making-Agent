"""Fail-safe boundary between an external tournament API and the quoting strategy."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass
import logging
import math
import threading
from typing import Any

from amm.risk import RiskGuard

logger = logging.getLogger(__name__)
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

MAX_L2_LEVELS = 200
MAX_EVENTS_PER_TICK = 10_000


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
        """Return raw market payload dict or None on timeout/disconnect."""

    @abstractmethod
    def send_quotes(self, quotes: QuoteIntent) -> None:
        """Cancel/replace resting quotes. None bid/ask means cancel/pull that side."""


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _valid_pos_int(val: Any) -> bool:
    return _is_strict_int(val) and val > 0


def _valid_finite_float(val: Any, *, min_val: float | None = None, positive: bool = False) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    if positive and f <= 0.0:
        return None
    if min_val is not None and f < min_val:
        return None
    return f


def _parse_l2_levels(raw_levels: Any, *, descending: bool) -> tuple[L2Level, ...] | None:
    if not isinstance(raw_levels, (list, tuple)) or len(raw_levels) > MAX_L2_LEVELS:
        return None
    levels: list[L2Level] = []
    prev_price: int | None = None
    for entry in raw_levels:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            return None
        p, q = entry
        if not _valid_pos_int(p) or not _valid_pos_int(q):
            return None
        if prev_price is not None:
            if descending and p >= prev_price:
                return None
            if not descending and p <= prev_price:
                return None
        prev_price = p
        levels.append(L2Level(price_ticks=p, qty=q, order_count=1))
    return tuple(levels)


def parse_observation(raw: dict[str, Any] | None, *, last_ts: int | None = None) -> ParsedFeedTick | None:
    """Strictly validate raw feed payloads. Returns None on malformed, crossed, NaN, or duplicate/stale data."""
    if not isinstance(raw, dict):
        return None
    try:
        ts = raw["ts"]
        if not _is_strict_int(ts) or ts < 0:
            return None
        if last_ts is not None and ts <= last_ts:
            return None

        bb = raw.get("best_bid")
        ba = raw.get("best_ask")
        if bb is not None and not _valid_pos_int(bb):
            return None
        if ba is not None and not _valid_pos_int(ba):
            return None
        if bb is not None and ba is not None and bb >= ba:
            return None

        inv = raw["inventory"]
        if not _is_strict_int(inv):
            return None

        bid_size = raw.get("bid_size", 0)
        ask_size = raw.get("ask_size", 0)
        if not _is_strict_int(bid_size) or bid_size < 0:
            return None
        if not _is_strict_int(ask_size) or ask_size < 0:
            return None

        bids_raw = raw.get("bids")
        asks_raw = raw.get("asks")
        if bids_raw is not None:
            bids = _parse_l2_levels(bids_raw, descending=True)
            if bids is None:
                return None
        else:
            bids = (L2Level(bb, bid_size, 1),) if bb is not None else ()

        if asks_raw is not None:
            asks = _parse_l2_levels(asks_raw, descending=False)
            if asks is None:
                return None
        else:
            asks = (L2Level(ba, ask_size, 1),) if ba is not None else ()

        if bids and asks and bids[0].price_ticks >= asks[0].price_ticks:
            return None
        if bb is not None and bids_raw is not None and (not bids or bids[0].price_ticks != bb):
            return None
        if ba is not None and asks_raw is not None and (not asks or asks[0].price_ticks != ba):
            return None

        last_trade = raw.get("last_trade_ticks")
        if last_trade is not None and not _valid_pos_int(last_trade):
            return None

        tick_size = _valid_finite_float(raw.get("tick_size", 0.01), positive=True)
        lot_size = _valid_finite_float(raw.get("lot_size", 1.0), positive=True)
        cash = _valid_finite_float(raw.get("cash", 0.0))
        c2t = _valid_finite_float(raw.get("cancel_to_trade_ratio", 0.0), min_val=0.0)
        if tick_size is None or lot_size is None or cash is None or c2t is None:
            return None

        raw_tape = raw.get("tape", ())
        raw_fills = raw.get("my_fills", ())
        if not isinstance(raw_tape, (list, tuple)) or len(raw_tape) > MAX_EVENTS_PER_TICK:
            return None
        if not isinstance(raw_fills, (list, tuple)) or len(raw_fills) > MAX_EVENTS_PER_TICK:
            return None

        snapshot = L2Snapshot(
            timestamp=ts,
            bids=bids,
            asks=asks,
            last_trade_ticks=last_trade,
            tick_size=tick_size,
            lot_size=lot_size,
        )

        tape_items = tuple(_coerce_trade(t, ts) for t in raw_tape)
        fill_items = tuple(_coerce_fill(f, ts) for f in raw_fills)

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
        if item.price_ticks <= 0 or item.qty <= 0:
            raise ValueError("Invalid Trade bounds")
        return item
    side_val = item["side"]
    side = side_val if isinstance(side_val, Side) else Side(str(side_val).upper())
    price = item["price_ticks"]
    qty = item["qty"]
    ts = item.get("ts", default_ts)
    trade_id = item.get("trade_id", 0)
    maker_oid = item.get("maker_order_id", 0)
    taker_oid = item.get("taker_order_id", 0)
    if (
        not _valid_pos_int(price)
        or not _valid_pos_int(qty)
        or not _is_strict_int(ts)
        or ts < 0
        or not _is_strict_int(trade_id)
        or not _is_strict_int(maker_oid)
        or not _is_strict_int(taker_oid)
    ):
        raise ValueError("Invalid Trade fields")
    return Trade(
        trade_id=trade_id,
        timestamp=ts,
        price_ticks=price,
        qty=qty,
        aggressor_side=side,
        maker_id=str(item.get("maker_id", "")),
        taker_id=str(item.get("taker_id", "")),
        maker_order_id=maker_oid,
        taker_order_id=taker_oid,
    )


def _coerce_fill(item: Any, default_ts: int) -> Fill:
    if isinstance(item, Fill):
        if item.price_ticks <= 0 or item.qty <= 0 or not math.isfinite(item.fee_ticks):
            raise ValueError("Invalid Fill bounds")
        return item
    side_val = item["side"]
    side = side_val if isinstance(side_val, Side) else Side(str(side_val).upper())
    price = item["price_ticks"]
    qty = item["qty"]
    ts = item.get("ts", default_ts)
    fee = _valid_finite_float(item.get("fee_ticks", 0.0))
    order_id = item.get("order_id", 0)
    is_maker = item.get("is_maker", True)
    if (
        not _valid_pos_int(price)
        or not _valid_pos_int(qty)
        or not _is_strict_int(ts)
        or ts < 0
        or fee is None
        or not _is_strict_int(order_id)
        or not isinstance(is_maker, bool)
    ):
        raise ValueError("Invalid Fill fields")
    return Fill(
        timestamp=ts,
        order_id=order_id,
        side=side,
        price_ticks=price,
        qty=qty,
        is_maker=is_maker,
        fee_ticks=fee,
    )


class AgentRunner:
    """Fail-safe execution loop wrapping feed validation, strategy quoting, and RiskGuard."""

    def __init__(
        self,
        adapter: TournamentAdapter,
        strategy: MarketMakerStrategy,
        config: AgentConfig | None = None,
        *,
        cash_includes_fees: bool = False,
    ) -> None:
        self.adapter = adapter
        self.strategy = strategy
        self.config = config or AgentConfig(agent_id=strategy.agent_id)
        self.cash_includes_fees = cash_includes_fees
        self.guard = RiskGuard(self.config)
        self._lock = threading.RLock()
        self.bad_ticks: int = 0
        self.send_errors: int = 0
        self._last_ts: int | None = None
        self._last_mid: float | None = None
        self._peak_equity: float | None = None
        self._cumulative_fees_ticks: float = 0.0
        self._seen_fill_keys: OrderedDict[tuple[int, int, Side, int, int, bool, float, int], None] = OrderedDict()
        self._max_seen_fills: int = 20_000

    def health_status(self) -> dict[str, Any]:
        """Return runtime diagnostics for operational health checks."""
        with self._lock:
            return {
                "agent_id": self.config.agent_id,
                "bad_ticks": self.bad_ticks,
                "send_errors": self.send_errors,
                "kill_switch_tripped": self.guard.kill_switch_tripped,
                "last_ts": self._last_ts,
                "cumulative_fees_ticks": self._cumulative_fees_ticks,
                "seen_fills_cached": len(self._seen_fill_keys),
            }

    def shutdown(self) -> QuoteIntent:
        """Gracefully cancel all resting quotes before worker exit."""
        with self._lock:
            logger.info("AgentRunner shutting down; pulling all resting quotes (agent_id=%s)", self.config.agent_id)
            return self._pull_all("graceful_shutdown")

    def _pull_all(self, reason: str) -> QuoteIntent:
        pull = QuoteIntent(
            bid_ticks=None,
            bid_qty=0,
            ask_ticks=None,
            ask_qty=0,
            cancel_existing=True,
            reason=reason,
        )
        try:
            self.adapter.send_quotes(pull)
        except Exception:
            logger.exception("Failed to send pull-quotes intent (reason=%s)", reason)
        return pull

    def step(self) -> QuoteIntent:
        """Poll one tick, validate strictly, pull quotes on bad data or exceptions, else quote safely."""
        with self._lock:
            try:
                raw_payload = self.adapter.poll()
            except Exception:
                self.bad_ticks += 1
                logger.warning("Adapter poll raised exception (bad_ticks=%d)", self.bad_ticks, exc_info=True)
                return self._pull_all("adapter_poll_error")

            parsed = parse_observation(raw_payload, last_ts=self._last_ts)
            if parsed is None:
                self.bad_ticks += 1
                logger.warning("Rejected malformed or stale observation (bad_ticks=%d)", self.bad_ticks)
                return self._pull_all("bad_or_stale_feed")

            self._last_ts = parsed.snapshot.timestamp
            mid = parsed.snapshot.mid_ticks if parsed.snapshot.mid_ticks is not None else self._last_mid
            self._last_mid = mid
            ref_mid = mid if mid is not None else 10_000.0

            deduped_fills: list[Fill] = []
            batch_counts: dict[tuple[int, int, Side, int, int, bool, float], int] = {}
            for f in parsed.recent_fills:
                base_key = (f.timestamp, f.order_id, f.side, f.price_ticks, f.qty, f.is_maker, f.fee_ticks)
                occ = batch_counts.get(base_key, 0)
                batch_counts[base_key] = occ + 1
                key = (*base_key, occ)
                if key in self._seen_fill_keys:
                    self._seen_fill_keys.move_to_end(key)
                else:
                    self._seen_fill_keys[key] = None
                    if len(self._seen_fill_keys) > self._max_seen_fills:
                        self._seen_fill_keys.popitem(last=False)
                    self._cumulative_fees_ticks += f.fee_ticks
                    deduped_fills.append(f)

            fee_offset = 0.0 if self.cash_includes_fees else self._cumulative_fees_ticks
            equity = parsed.cash_ticks + parsed.inventory * ref_mid - fee_offset
            if self._peak_equity is None:
                self._peak_equity = equity
            else:
                self._peak_equity = max(self._peak_equity, equity)
            drawdown = max(0.0, self._peak_equity - equity)

            try:
                raw_intent = self.strategy.on_step(
                    snapshot=parsed.snapshot,
                    recent_trades=parsed.recent_trades,
                    recent_fills=tuple(deduped_fills),
                    inventory=parsed.inventory,
                    equity_ticks=equity,
                    drawdown_ticks=drawdown,
                    cancel_to_trade_ratio=parsed.cancel_to_trade_ratio,
                )
            except Exception:
                self.bad_ticks += 1
                logger.exception("Strategy on_step raised exception; pulling all quotes")
                return self._pull_all("strategy_exception")

            safe_intent = self.guard.sanitize(
                raw_intent,
                inventory=parsed.inventory,
                reference_mid_ticks=ref_mid,
                drawdown_ticks=drawdown,
                best_bid=parsed.snapshot.best_bid,
                best_ask=parsed.snapshot.best_ask,
            )
            try:
                self.adapter.send_quotes(safe_intent)
            except Exception:
                self.bad_ticks += 1
                self.send_errors += 1
                logger.exception("Adapter send_quotes raised exception (send_errors=%d)", self.send_errors)
                return QuoteIntent(
                    bid_ticks=None,
                    bid_qty=0,
                    ask_ticks=None,
                    ask_qty=0,
                    cancel_existing=True,
                    reason="adapter_send_error",
                    telemetry=safe_intent.telemetry,
                )

            self.bad_ticks = 0
            self.send_errors = 0
            return safe_intent
