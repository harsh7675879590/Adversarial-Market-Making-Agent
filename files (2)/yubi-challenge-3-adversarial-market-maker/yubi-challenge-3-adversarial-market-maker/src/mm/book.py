"""Limit order book with strict price-time priority, IOC support and self-trade prevention."""
from __future__ import annotations

import heapq
from collections import deque

from .types import Fill, Order, Side


class OrderBook:
    def __init__(self) -> None:
        self._levels: dict[Side, dict[int, deque[Order]]] = {Side.BUY: {}, Side.SELL: {}}
        self._heaps: dict[Side, list[int]] = {Side.BUY: [], Side.SELL: []}  # bids store -price
        self._orders: dict[int, Order] = {}
        self._next_id = 1

    # ---- price discovery -------------------------------------------------
    def _best(self, side: Side) -> int | None:
        heap, levels = self._heaps[side], self._levels[side]
        while heap:
            p = -heap[0] if side is Side.BUY else heap[0]
            if p in levels:
                return p
            heapq.heappop(heap)  # lazy deletion of dead levels
        return None

    def best_bid(self) -> int | None:
        return self._best(Side.BUY)

    def best_ask(self) -> int | None:
        return self._best(Side.SELL)

    def level_qty(self, side: Side, price: int) -> int:
        return sum(o.qty for o in self._levels[side].get(price, ()))

    # ---- mutation --------------------------------------------------------
    def submit(self, owner: str, side: Side, price: int, qty: int, ts: int,
               ioc: bool = False) -> tuple[int, list[Fill]]:
        if qty <= 0 or price <= 0:
            raise ValueError("qty and price must be positive")
        oid = self._next_id
        self._next_id += 1
        order = Order(oid, owner, side, price, qty, ts)
        fills: list[Fill] = []
        opp = Side.SELL if side is Side.BUY else Side.BUY
        while order.qty > 0:
            bp = self._best(opp)
            if bp is None:
                break
            if (side is Side.BUY and bp > price) or (side is Side.SELL and bp < price):
                break
            level = self._levels[opp][bp]
            maker = level[0]
            if maker.owner == owner:  # self-trade prevention: cancel the resting order
                level.popleft()
                del self._orders[maker.id]
                if not level:
                    del self._levels[opp][bp]
                continue
            q = min(order.qty, maker.qty)
            fills.append(Fill(ts, maker.id, oid, maker.owner, owner, side, bp, q))
            order.qty -= q
            maker.qty -= q
            if maker.qty == 0:
                level.popleft()
                del self._orders[maker.id]
                if not level:
                    del self._levels[opp][bp]
        if order.qty > 0 and not ioc:
            lv = self._levels[side]
            if price not in lv:
                lv[price] = deque()
                heapq.heappush(self._heaps[side], -price if side is Side.BUY else price)
            lv[price].append(order)
            self._orders[oid] = order
        return oid, fills

    def cancel(self, oid: int) -> bool:
        o = self._orders.pop(oid, None)
        if o is None:
            return False
        level = self._levels[o.side][o.price]
        level.remove(o)
        if not level:
            del self._levels[o.side][o.price]
        return True

    def cancel_all(self, owner: str) -> int:
        ids = [o.id for o in self._orders.values() if o.owner == owner]
        for i in ids:
            self.cancel(i)
        return len(ids)

    # ---- introspection ---------------------------------------------------
    def snapshot(self, depth: int = 5):
        bids = [(p, self.level_qty(Side.BUY, p)) for p in sorted(self._levels[Side.BUY], reverse=True)[:depth]]
        asks = [(p, self.level_qty(Side.SELL, p)) for p in sorted(self._levels[Side.SELL])[:depth]]
        return bids, asks

    def open_orders(self, owner: str | None = None) -> list[Order]:
        return [o for o in self._orders.values() if owner is None or o.owner == owner]

    def check_invariants(self) -> None:
        """Raises AssertionError if the book is corrupt. Used by tests and `check=True` runs."""
        bb, ba = self.best_bid(), self.best_ask()
        assert bb is None or ba is None or bb < ba, f"crossed book {bb}/{ba}"
        seen = 0
        for side, levels in self._levels.items():
            for price, dq in levels.items():
                assert dq, "empty level retained"
                for o in dq:
                    assert o.qty > 0 and o.price == price and o.side is side
                    assert self._orders.get(o.id) is o
                    seen += 1
        assert seen == len(self._orders), "order index out of sync"
