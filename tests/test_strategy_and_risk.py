"""Unit and edge-case tests for RiskGuard, ToxicityEstimator, and AdversarialMarketMaker."""

from amm.risk import RiskGuard
from amm.strategy import AdversarialMarketMaker
from amm.toxicity import ToxicityEstimator
from amm.types import AgentConfig, Fill, L2Level, L2Snapshot, QuoteIntent, Side, Trade


def _snap(ts: int, bb: int, bq: int, ba: int, aq: int) -> L2Snapshot:
    return L2Snapshot(
        timestamp=ts,
        bids=(L2Level(bb, bq, 1),),
        asks=(L2Level(ba, aq, 1),),
        last_trade_ticks=(bb + ba) // 2,
        tick_size=0.01,
        lot_size=1.0,
    )


def test_risk_guard_clamps_inventory_crossed_quotes_and_kill_switch() -> None:
    cfg = AgentConfig(max_inventory=10, max_order_qty=6, max_drawdown_ticks=100.0, price_collar_ticks=20)
    guard = RiskGuard(cfg)

    # Near max long inventory (+8): bid_qty must be clamped to <= 2, crossed quotes repaired.
    raw = QuoteIntent(bid_ticks=1005, bid_qty=6, ask_ticks=1003, ask_qty=6)
    safe = guard.sanitize(raw, inventory=8, reference_mid_ticks=1000.0, drawdown_ticks=10.0)
    assert safe.bid_qty <= 2
    assert safe.ask_qty == 6
    assert safe.bid_ticks is not None and safe.ask_ticks is not None
    assert safe.bid_ticks < safe.ask_ticks

    # Drawdown breach triggers sticky kill switch: only inventory-reducing ask allowed.
    killed = guard.sanitize(raw, inventory=5, reference_mid_ticks=1000.0, drawdown_ticks=120.0)
    assert guard.kill_switch_tripped is True
    assert killed.bid_qty == 0 and killed.bid_ticks is None
    assert killed.ask_qty <= 5


def test_vpin_and_markout_respond_to_toxic_flow() -> None:
    cfg = AgentConfig(vpin_bucket_volume=10, vpin_window_buckets=4, markout_horizon=2)
    est = ToxicityEstimator(cfg)

    # Balanced flow -> low VPIN.
    for t in range(1, 5):
        trades = (
            Trade(t * 2 - 1, t, 1000, 5, Side.BID, "m", "t", 1, 2),
            Trade(t * 2, t, 1000, 5, Side.ASK, "m", "t", 3, 4),
        )
        sig_bal = est.update(_snap(t, 999, 10, 1001, 10), trades, (), cancel_to_trade_ratio=1.0)
    assert sig_bal.vpin < 0.2

    # One-sided toxic buying + adverse fill markout -> high VPIN and positive adverse markout.
    est.update(
        _snap(5, 999, 10, 1001, 10),
        (),
        (Fill(timestamp=5, order_id=9, side=Side.ASK, price_ticks=1001, qty=4, is_maker=True, fee_ticks=0.0),),
        cancel_to_trade_ratio=1.0,
    )
    for t in range(6, 11):
        trades = (Trade(100 + t, t, 1005, 10, Side.BID, "m", "t", 1, 2),)
        sig_tox = est.update(_snap(t, 1004, 10, 1006, 10), trades, (), cancel_to_trade_ratio=1.0)

    assert sig_tox.vpin > 0.75
    assert sig_tox.adverse_markout_ticks > 0.5


def test_spoof_dampening_and_asymmetric_spread_protection() -> None:
    mm = AdversarialMarketMaker(AgentConfig(vpin_bucket_volume=10, vpin_window_buckets=3))

    # Build upward toxic buy pressure (8 buy / 2 sell -> VPIN = 0.60, defensive but quoting).
    for t in range(1, 5):
        trades = (
            Trade(t * 2 - 1, t, 1001, 8, Side.BID, "m", "t", 1, 2),
            Trade(t * 2, t, 1001, 2, Side.ASK, "m", "t", 3, 4),
        )
        intent = mm.on_step(
            _snap(t, 999, 5, 1001, 5),
            trades,
            (),
            inventory=0,
            equity_ticks=0.0,
            drawdown_ticks=0.0,
            cancel_to_trade_ratio=12.0,
        )

    assert intent.reason == "defensive_toxic_flow"
    assert intent.telemetry["ask_half_spread"] > intent.telemetry["bid_half_spread"]
    assert intent.bid_ticks is not None and intent.ask_ticks is not None
    assert intent.bid_ticks < intent.ask_ticks

    # Extreme 100% one-sided flow triggers VPIN circuit breaker when flat.
    for t in range(5, 9):
        trades = (Trade(10 + t, t, 1001, 10, Side.BID, "m", "t", 1, 2),)
        halted = mm.on_step(
            _snap(t, 999, 5, 1001, 5),
            trades,
            (),
            inventory=0,
            equity_ticks=0.0,
            drawdown_ticks=0.0,
            cancel_to_trade_ratio=12.0,
        )
    assert halted.reason == "vpin_circuit_breaker"
    assert halted.bid_ticks is None and halted.ask_ticks is None
