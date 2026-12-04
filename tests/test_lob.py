"""Unit and edge-case tests for the Limit Order Book matching engine."""

from amm.lob import LimitOrderBook
from amm.types import MarketConfig, OrderType, Side


def test_fifo_price_time_priority_and_partial_fills() -> None:
    lob = LimitOrderBook(MarketConfig(maker_fee_bps=0.0, taker_fee_bps=0.0))
    oid1, _, _ = lob.submit_order("mm1", Side.ASK, 5, 1005, timestamp=1)
    oid2, _, _ = lob.submit_order("mm2", Side.ASK, 5, 1005, timestamp=2)
    lob.submit_order("mm3", Side.ASK, 4, 1006, timestamp=3)

    _, trades, _ = lob.submit_order("taker", Side.BID, 7, 1006, timestamp=4)
    assert len(trades) == 2
    assert trades[0].maker_id == "mm1" and trades[0].maker_order_id == oid1 and trades[0].qty == 5
    assert trades[1].maker_id == "mm2" and trades[1].maker_order_id == oid2 and trades[1].qty == 2
    assert trades[0].price_ticks == 1005 and trades[1].price_ticks == 1005

    snap = lob.snapshot(timestamp=5)
    assert snap.best_ask == 1005
    assert snap.best_ask_qty == 3  # 5 - 2 remaining on mm2
    lob.assert_book_uncrossed()


def test_self_trade_prevention_cancels_resting_order() -> None:
    lob = LimitOrderBook(MarketConfig(stp_enabled=True))
    lob.submit_order("mm", Side.ASK, 4, 1010, timestamp=1)
    lob.submit_order("other", Side.ASK, 4, 1010, timestamp=2)

    _, trades, _ = lob.submit_order("mm", Side.BID, 3, 1010, timestamp=3)
    assert lob.stp_prevented_count == 1
    assert len(trades) == 1
    assert trades[0].maker_id == "other"
    assert trades[0].taker_id == "mm"
    assert trades[0].maker_id != trades[0].taker_id


def test_cancel_order_and_accounting_identity() -> None:
    cfg = MarketConfig(maker_fee_bps=-1.0, taker_fee_bps=2.0)
    lob = LimitOrderBook(cfg)
    oid_a, _, _ = lob.submit_order("mm", Side.BID, 10, 995, timestamp=1)
    oid_b, _, _ = lob.submit_order("mm", Side.BID, 5, 996, timestamp=2)
    assert lob.cancel_order(oid_a) is True
    assert lob.cancel_order(oid_a) is False  # Idempotent cancel

    lob.submit_order("taker", Side.ASK, 5, 996, timestamp=3, order_type=OrderType.IOC)
    assert lob.resting_orders_for_agent("mm") == ()
    assert lob.cancel_order(oid_b) is False

    mm_ledger = lob.get_ledger("mm")
    tk_ledger = lob.get_ledger("taker")
    assert mm_ledger.inventory == 5
    assert tk_ledger.inventory == -5
    mark = 1000.0
    assert mm_ledger.equity_ticks(mark) == (
        mm_ledger.cash_ticks + mm_ledger.inventory * mark - mm_ledger.fees_paid_ticks
    )
