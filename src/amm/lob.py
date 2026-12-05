"""Deterministic price-time priority Limit Order Book and matching engine."""

from __future__ import annotations

from bisect import insort
from collections import OrderedDict
from dataclasses import dataclass

from amm.types import (
    Fill,
    L2Level,
    L2Snapshot,
    MarketConfig,
    Order,
    OrderType,
    Side,
    Trade,
)


@dataclass(slots=True)
class _RestingOrder:
    order_id: int
    agent_id: str
    side: Side
    price_ticks: int
    remaining_qty: int
    timestamp: int


@dataclass(slots=True)
class AgentLedger:
    """Real-time position, cash (in ticks), and execution statistics per participant."""

    inventory: int = 0
    cash_ticks: float = 0.0
    fees_paid_ticks: float = 0.0
    maker_fills: int = 0
    taker_fills: int = 0
    volume_traded: int = 0

    def equity_ticks(self, mark_price_ticks: float) -> float:
        """Mark-to-market equity: cash + inventory * mark_price - cumulative_fees."""
        return self.cash_ticks + self.inventory * mark_price_ticks - self.fees_paid_ticks


class LimitOrderBook:
    """Deterministic FIFO price-time priority LOB with self-trade prevention."""

    def __init__(self, config: MarketConfig | None = None) -> None:
        self.config = config or MarketConfig()
        self._bids: dict[int, OrderedDict[int, _RestingOrder]] = {}
        self._asks: dict[int, OrderedDict[int, _RestingOrder]] = {}
        self._bid_prices: list[int] = []  # Ascending; best bid is _bid_prices[-1]
        self._ask_prices: list[int] = []  # Ascending; best ask is _ask_prices[0]
        self._order_index: dict[int, _RestingOrder] = {}
        self._agent_orders: dict[str, set[int]] = {}
        self._ledgers: dict[str, AgentLedger] = {}

        self._next_order_id = 1
        self._next_trade_id = 1
        self.last_trade_ticks: int | None = self.config.initial_mid_ticks
        self.stp_prevented_count: int = 0
        self.submitted_orders_count: int = 0
        self.cancelled_orders_count: int = 0
        self.trade_count: int = 0

    def next_order_id(self) -> int:
        oid = self._next_order_id
        self._next_order_id += 1
        return oid

    def get_ledger(self, agent_id: str) -> AgentLedger:
        ledger = self._ledgers.get(agent_id)
        if ledger is None:
            ledger = AgentLedger()
            self._ledgers[agent_id] = ledger
        return ledger

    def best_bid(self) -> int | None:
        return self._bid_prices[-1] if self._bid_prices else None

    def best_ask(self) -> int | None:
        return self._ask_prices[0] if self._ask_prices else None

    def mid_ticks(self) -> float:
        bb = self.best_bid()
        ba = self.best_ask()
        if bb is not None and ba is not None:
            return 0.5 * (bb + ba)
        if bb is not None:
            return float(bb)
        if ba is not None:
            return float(ba)
        if self.last_trade_ticks is not None:
            return float(self.last_trade_ticks)
        return float(self.config.initial_mid_ticks)

    def assert_book_uncrossed(self) -> None:
        bb = self.best_bid()
        ba = self.best_ask()
        if bb is not None and ba is not None and bb >= ba:
            raise AssertionError(f"Crossed order book detected: best_bid={bb} >= best_ask={ba}")

    def submit_order(
        self,
        agent_id: str,
        side: Side,
        qty: int,
        price_ticks: int,
        timestamp: int,
        order_type: OrderType = OrderType.LIMIT,
    ) -> tuple[int, list[Trade], dict[str, list[Fill]]]:
        """Submit an order, match against opposing levels, and rest remainder if LIMIT."""
        oid = self.next_order_id()
        order = Order(
            order_id=oid,
            agent_id=agent_id,
            side=side,
            price_ticks=price_ticks,
            qty=qty,
            timestamp=timestamp,
            order_type=order_type,
        )
        self.submitted_orders_count += 1
        remaining = order.qty
        trades: list[Trade] = []
        fills_by_agent: dict[str, list[Fill]] = {}

        opp_book = self._asks if side is Side.BID else self._bids
        opp_prices = self._ask_prices if side is Side.BID else self._bid_prices

        while remaining > 0 and opp_prices:
            best_opp_price = opp_prices[0] if side is Side.BID else opp_prices[-1]

            if order.order_type is not OrderType.MARKET:
                crosses = (
                    order.price_ticks >= best_opp_price
                    if side is Side.BID
                    else order.price_ticks <= best_opp_price
                )
                if not crosses:
                    break

            level = opp_book[best_opp_price]
            while remaining > 0 and level:
                resting_id, resting = next(iter(level.items()))

                if self.config.stp_enabled and resting.agent_id == order.agent_id:
                    # Cancel-resting Self-Trade Prevention: never execute wash trades or inflate spoof cancel counts.
                    self.stp_prevented_count += 1
                    self._remove_resting_order(resting_id, count_cancel=False)
                    continue

                match_qty = min(remaining, resting.remaining_qty)
                exec_price = resting.price_ticks
                remaining -= match_qty
                resting.remaining_qty -= match_qty

                trade = Trade(
                    trade_id=self._next_trade_id,
                    timestamp=timestamp,
                    price_ticks=exec_price,
                    qty=match_qty,
                    aggressor_side=order.side,
                    maker_id=resting.agent_id,
                    taker_id=order.agent_id,
                    maker_order_id=resting.order_id,
                    taker_order_id=order.order_id,
                )
                self._next_trade_id += 1
                self.trade_count += 1
                self.last_trade_ticks = exec_price
                trades.append(trade)

                maker_fee = exec_price * match_qty * (self.config.maker_fee_bps / 10_000.0)
                taker_fee = exec_price * match_qty * (self.config.taker_fee_bps / 10_000.0)

                maker_fill = Fill(
                    timestamp=timestamp,
                    order_id=resting.order_id,
                    side=resting.side,
                    price_ticks=exec_price,
                    qty=match_qty,
                    is_maker=True,
                    fee_ticks=maker_fee,
                )
                taker_fill = Fill(
                    timestamp=timestamp,
                    order_id=order.order_id,
                    side=order.side,
                    price_ticks=exec_price,
                    qty=match_qty,
                    is_maker=False,
                    fee_ticks=taker_fee,
                )
                self._apply_fill(resting.agent_id, maker_fill)
                self._apply_fill(order.agent_id, taker_fill)
                fills_by_agent.setdefault(resting.agent_id, []).append(maker_fill)
                fills_by_agent.setdefault(order.agent_id, []).append(taker_fill)

                if resting.remaining_qty == 0:
                    self._remove_resting_order(resting.order_id, count_cancel=False)

        if remaining > 0 and order.order_type is OrderType.LIMIT:
            self._add_resting_order(
                _RestingOrder(
                    order_id=order.order_id,
                    agent_id=order.agent_id,
                    side=order.side,
                    price_ticks=order.price_ticks,
                    remaining_qty=remaining,
                    timestamp=timestamp,
                )
            )

        return order.order_id, trades, fills_by_agent

    def cancel_order(self, order_id: int) -> bool:
        """Cancel a resting order by ID. Returns True if found and removed."""
        if order_id not in self._order_index:
            return False
        self._remove_resting_order(order_id, count_cancel=True)
        return True

    def cancel_agent_orders(self, agent_id: str) -> int:
        """Cancel all resting orders belonging to agent_id."""
        order_ids = list(self._agent_orders.get(agent_id, ()))
        for oid in order_ids:
            self._remove_resting_order(oid, count_cancel=True)
        return len(order_ids)

    def resting_orders_for_agent(self, agent_id: str) -> tuple[Order, ...]:
        """Inspect currently resting orders for an agent."""
        out: list[Order] = []
        for oid in self._agent_orders.get(agent_id, ()):
            ro = self._order_index[oid]
            out.append(
                Order(
                    order_id=ro.order_id,
                    agent_id=ro.agent_id,
                    side=ro.side,
                    price_ticks=ro.price_ticks,
                    qty=ro.remaining_qty,
                    timestamp=ro.timestamp,
                    order_type=OrderType.LIMIT,
                )
            )
        return tuple(out)

    def snapshot(self, timestamp: int, depth: int | None = None) -> L2Snapshot:
        """Build an immutable L2 market snapshot up to requested depth."""
        max_levels = depth or self.config.l2_depth
        bid_levels: list[L2Level] = []
        for p in reversed(self._bid_prices[-max_levels:]):
            lvl = self._bids[p]
            bid_levels.append(
                L2Level(
                    price_ticks=p,
                    qty=sum(o.remaining_qty for o in lvl.values()),
                    order_count=len(lvl),
                )
            )

        ask_levels: list[L2Level] = []
        for p in self._ask_prices[:max_levels]:
            lvl = self._asks[p]
            ask_levels.append(
                L2Level(
                    price_ticks=p,
                    qty=sum(o.remaining_qty for o in lvl.values()),
                    order_count=len(lvl),
                )
            )

        return L2Snapshot(
            timestamp=timestamp,
            bids=tuple(bid_levels),
            asks=tuple(ask_levels),
            last_trade_ticks=self.last_trade_ticks,
            tick_size=self.config.tick_size,
            lot_size=self.config.lot_size,
        )

    def _add_resting_order(self, resting: _RestingOrder) -> None:
        book = self._bids if resting.side is Side.BID else self._asks
        prices = self._bid_prices if resting.side is Side.BID else self._ask_prices
        level = book.get(resting.price_ticks)
        if level is None:
            level = OrderedDict()
            book[resting.price_ticks] = level
            insort(prices, resting.price_ticks)
        level[resting.order_id] = resting
        self._order_index[resting.order_id] = resting
        self._agent_orders.setdefault(resting.agent_id, set()).add(resting.order_id)

    def _remove_resting_order(self, order_id: int, *, count_cancel: bool) -> None:
        resting = self._order_index.pop(order_id)
        book = self._bids if resting.side is Side.BID else self._asks
        prices = self._bid_prices if resting.side is Side.BID else self._ask_prices
        level = book[resting.price_ticks]
        del level[order_id]
        if not level:
            del book[resting.price_ticks]
            prices.remove(resting.price_ticks)
        agent_set = self._agent_orders.get(resting.agent_id)
        if agent_set is not None:
            agent_set.discard(order_id)
            if not agent_set:
                del self._agent_orders[resting.agent_id]
        if count_cancel:
            self.cancelled_orders_count += 1

    def _apply_fill(self, agent_id: str, fill: Fill) -> None:
        ledger = self.get_ledger(agent_id)
        signed_qty = fill.side.sign * fill.qty
        ledger.inventory += signed_qty
        # Buying costs cash; selling adds cash.
        ledger.cash_ticks -= signed_qty * fill.price_ticks
        ledger.fees_paid_ticks += fill.fee_ticks
        ledger.volume_traded += fill.qty
        if fill.is_maker:
            ledger.maker_fills += 1
        else:
            ledger.taker_fills += 1
