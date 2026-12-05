"""Stage 1 reproduction tests for backend audit findings (expected to fail before fixes)."""

from pathlib import Path
import pytest

from amm.adapter import AgentRunner, TournamentAdapter, parse_observation
from amm.adversaries import RegimeConfig
from amm.cli import _render_html_report
from amm.lob import LimitOrderBook
from amm.risk import RiskGuard
from amm.simulator import evaluate_suite
from amm.strategy import AdversarialMarketMaker
from amm.types import AgentConfig, Fill, L2Level, L2Snapshot, MarketConfig, QuoteIntent, Side


def test_one_sided_snapshot_mid_uses_available_touch_not_stale_trade() -> None:
    snap = L2Snapshot(
        timestamp=10,
        bids=(L2Level(10_050, 5, 1),),
        asks=(),
        last_trade_ticks=10_000,
        tick_size=0.01,
        lot_size=1.0,
    )
    assert snap.mid_ticks == 10_050.0


def test_risk_guard_kill_switch_does_not_resurrect_zero_ask_qty() -> None:
    cfg = AgentConfig(max_inventory=20, base_order_qty=4, max_order_qty=10, max_drawdown_ticks=100.0)
    guard = RiskGuard(cfg)
    # Strategy intentionally pulls ask (ask_qty=0) while long and kill-switch trips.
    raw = QuoteIntent(bid_ticks=998, bid_qty=0, ask_ticks=1002, ask_qty=0, reason="vpin_halt")
    safe = guard.sanitize(raw, inventory=5, reference_mid_ticks=1000.0, drawdown_ticks=150.0)
    assert safe.ask_qty == 0 and safe.ask_ticks is None


def test_agent_runner_accounts_for_fill_fees_in_equity_drawdown() -> None:
    class FeeFeedAdapter(TournamentAdapter):
        def __init__(self) -> None:
            self.calls = 0
            self.sent: list[QuoteIntent] = []

        def poll(self):
            self.calls += 1
            if self.calls == 1:
                return {"ts": 1, "best_bid": 999, "best_ask": 1001, "bid_size": 5, "ask_size": 5, "inventory": 0, "cash": 0.0}
            return {
                "ts": 2,
                "best_bid": 999,
                "best_ask": 1001,
                "bid_size": 5,
                "ask_size": 5,
                "inventory": 0,
                "cash": 0.0,
                "my_fills": [{"ts": 2, "order_id": 1, "side": "BID", "price_ticks": 1000, "qty": 1, "is_maker": False, "fee_ticks": 500.0}],
            }

        def send_quotes(self, quotes: QuoteIntent) -> None:
            self.sent.append(quotes)

    cfg = AgentConfig(max_drawdown_ticks=350.0)
    runner = AgentRunner(FeeFeedAdapter(), AdversarialMarketMaker(cfg), config=cfg)
    runner.step()
    q2 = runner.step()
    assert runner.guard.kill_switch_tripped is True
    assert q2.reason == "risk_kill_switch"


def test_parse_observation_rejects_duplicate_ts_and_unsorted_l2_levels() -> None:
    good = {"ts": 5, "best_bid": 1000, "best_ask": 1002, "bid_size": 4, "ask_size": 4, "inventory": 0, "cash": 0}
    assert parse_observation(good, last_ts=5) is None  # duplicate timestamp replay

    unsorted_bids = {**good, "bids": [[998, 2], [1000, 3]], "asks": [[1002, 2]]}
    unsorted_asks = {**good, "bids": [[1000, 2]], "asks": [[1004, 2], [1002, 3]]}
    assert parse_observation(unsorted_bids) is None
    assert parse_observation(unsorted_asks) is None


def test_evaluate_suite_rejects_zero_episodes_cleanly() -> None:
    with pytest.raises(ValueError):
        evaluate_suite(episodes_per_regime=0)


def test_config_rejects_invalid_zero_or_negative_bounds() -> None:
    with pytest.raises(ValueError):
        AgentConfig(vpin_bucket_volume=0)
    with pytest.raises(ValueError):
        AgentConfig(gamma_base=0.0)
    with pytest.raises(ValueError):
        MarketConfig(tick_size=0.0)
    with pytest.raises(ValueError):
        RegimeConfig(name="bad", steps=0)


def test_dashboard_distinguishes_missing_metrics_from_zero(tmp_path: Path) -> None:
    out = tmp_path / "empty_report.html"
    _render_html_report({}, [], out)
    html_txt = out.read_text(encoding="utf-8")
    assert "N/A" in html_txt
    assert "+0.0" not in html_txt


def test_stp_cancel_does_not_inflate_spoof_cancel_count() -> None:
    lob = LimitOrderBook(MarketConfig(stp_enabled=True))
    lob.submit_order("mm", Side.ASK, 5, 1005, timestamp=1)
    cancels_before = lob.cancelled_orders_count
    lob.submit_order("mm", Side.BID, 5, 1005, timestamp=2)
    assert lob.stp_prevented_count == 1
    assert lob.cancelled_orders_count == cancels_before
