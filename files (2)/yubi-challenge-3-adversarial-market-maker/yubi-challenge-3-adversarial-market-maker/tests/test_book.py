import random

from hypothesis import given, settings, strategies as st

from mm.book import OrderBook
from mm.ledger import Ledger
from mm.types import Side

B, S = Side.BUY, Side.SELL


def test_price_priority():
    b = OrderBook()
    b.submit("a", S, 102, 1, 0); b.submit("b", S, 101, 1, 0)
    _, fills = b.submit("t", B, 105, 1, 1, ioc=True)
    assert [(f.maker, f.price) for f in fills] == [("b", 101)]  # best price first, at the RESTING price


def test_time_priority_within_level():
    b = OrderBook()
    b.submit("first", S, 100, 2, 0); b.submit("second", S, 100, 2, 1)
    _, fills = b.submit("t", B, 100, 3, 2, ioc=True)
    assert [(f.maker, f.qty) for f in fills] == [("first", 2), ("second", 1)]


def test_partial_fill_leaves_remainder_and_ioc_does_not_rest():
    b = OrderBook()
    b.submit("m", S, 100, 5, 0)
    _, fills = b.submit("t", B, 100, 8, 1, ioc=True)
    assert sum(f.qty for f in fills) == 5 and b.best_bid() is None and b.best_ask() is None
    _, fills = b.submit("t", B, 100, 8, 2)  # GTC remainder rests
    assert fills == [] and b.best_bid() == 100


def test_cancel_and_cancel_all():
    b = OrderBook()
    oid, _ = b.submit("a", B, 99, 1, 0); b.submit("a", S, 101, 1, 0); b.submit("z", B, 98, 1, 0)
    assert b.cancel(oid) and not b.cancel(oid)  # double cancel is a no-op
    assert b.cancel_all("a") == 1 and b.best_bid() == 98 and b.best_ask() is None
    b.check_invariants()


def test_self_trade_prevention():
    b = OrderBook()
    b.submit("a", S, 100, 3, 0)
    _, fills = b.submit("a", B, 100, 3, 1)
    assert fills == []  # resting order cancelled, no wash trade
    b.check_invariants()


def test_rejects_bad_orders():
    b = OrderBook()
    for qty, px in [(0, 100), (-1, 100), (1, 0), (1, -5)]:
        try:
            b.submit("a", B, px, qty, 0)
            raise AssertionError("accepted invalid order")
        except ValueError:
            pass


op = st.tuples(st.sampled_from(["lim", "ioc", "cancel", "cancel_all"]), st.sampled_from(["a", "b", "c"]),
               st.sampled_from([B, S]), st.integers(95, 105), st.integers(1, 6))


@settings(max_examples=300, deadline=None)
@given(st.lists(op, min_size=1, max_size=80))
def test_random_ops_preserve_invariants(ops):
    """Never crossed, no double fills, quantity conserved, ledger zero-sum - under arbitrary op sequences."""
    b, led = OrderBook(), Ledger()
    placed: dict[int, int] = {}   # order id -> original qty
    filled: dict[int, int] = {}   # order id -> total filled
    for i, (kind, owner, side, px, qty) in enumerate(ops):
        if kind in ("lim", "ioc"):
            oid, fills = b.submit(owner, side, px, qty, i, ioc=(kind == "ioc"))
            placed[oid] = qty
            for f in fills:
                led.apply(f)
                filled[f.taker_id] = filled.get(f.taker_id, 0) + f.qty
                filled[f.maker_id] = filled.get(f.maker_id, 0) + f.qty
        elif kind == "cancel":
            b.cancel(random.Random(i).randint(1, max(1, len(placed))))
        else:
            b.cancel_all(owner)
        b.check_invariants()
    for oid, q in filled.items():
        assert q <= placed[oid], "order filled beyond its size (double fill)"
    assert led.is_zero_sum()
