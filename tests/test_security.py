"""Security and adversarial robustness regression tests."""

import math
from pathlib import Path
import time
import pytest

from amm.adapter import AgentRunner, MAX_L2_LEVELS, TournamentAdapter, parse_observation
from amm.cli import _render_html_report
from amm.risk import RiskAuditStats, RiskGuard
from amm.simulator import AgentMetrics
from amm.strategy import AdversarialMarketMaker
from amm.toxicity import ToxicityEstimator
from amm.types import AgentConfig, L2Level, L2Snapshot, Order, QuoteIntent, Side, Trade


def test_vpin_huge_trade_qty_is_o1_no_cpu_dos() -> None:
    est = ToxicityEstimator(AgentConfig(vpin_bucket_volume=30, vpin_window_buckets=12))
    snap = L2Snapshot(1, (L2Level(999, 5, 1),), (L2Level(1001, 5, 1),), 1000, 0.01, 1.0)
    huge_trade = (Trade(1, 1, 1000, 10_000_000_000, Side.BID, "m", "t", 1, 2),)
    t0 = time.perf_counter()
    sig = est.update(snap, huge_trade, (), cancel_to_trade_ratio=float("nan"))
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.05
    assert math.isfinite(sig.vpin) and sig.vpin == 1.0
    assert math.isfinite(sig.spoof_dampening)


def test_parse_observation_blocks_nan_inf_oversized_l2_and_crossed_levels() -> None:
    base = {
        "ts": 10,
        "best_bid": 10_000,
        "best_ask": 10_002,
        "bid_size": 4,
        "ask_size": 4,
        "inventory": 0,
        "cash": 0.0,
    }
    bad_cases = [
        {**base, "cash": float("nan")},
        {**base, "cash": float("inf")},
        {**base, "cancel_to_trade_ratio": float("inf")},
        {**base, "cancel_to_trade_ratio": -1.0},
        {**base, "tick_size": 0.0},
        {**base, "lot_size": float("nan")},
        {**base, "bid_size": True},
        {**base, "bids": [[10_005, 2]], "asks": [[10_002, 2]]},  # crossed L2
        {**base, "bids": [[10_000, -1]]},                       # negative L2 qty
        {**base, "bids": [[10_000, 1]] * (MAX_L2_LEVELS + 1)},  # oversized DoS L2
    ]
    for payload in bad_cases:
        assert parse_observation(payload) is None


def test_agent_runner_fails_safe_on_poll_and_strategy_exceptions() -> None:
    class FaultyAdapter(TournamentAdapter):
        def __init__(self) -> None:
            self.sent = []
            self.calls = 0

        def poll(self):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("socket timeout")
            return {"ts": 2, "best_bid": 10_000, "best_ask": 10_002, "bid_size": 4, "ask_size": 4, "inventory": 0, "cash": 0}

        def send_quotes(self, quotes: QuoteIntent) -> None:
            self.sent.append(quotes)

    class CrashingStrategy:
        agent_id = "crash_mm"
        def reset(self) -> None: pass
        def on_step(self, *args, **kwargs):
            raise ZeroDivisionError("boom")

    adapter = FaultyAdapter()
    runner = AgentRunner(adapter, CrashingStrategy())

    q1 = runner.step()
    assert q1.reason == "adapter_poll_error" and q1.bid_ticks is None and q1.ask_ticks is None
    q2 = runner.step()
    assert q2.reason == "strategy_exception" and q2.bid_ticks is None and q2.ask_ticks is None


def test_risk_guard_bad_qty_types_and_collar_after_post_only() -> None:
    cfg = AgentConfig(max_inventory=10, max_order_qty=5, price_collar_ticks=10)
    guard = RiskGuard(cfg)

    # Non-finite / string / bool qty must not crash RiskGuard.
    weird = QuoteIntent(bid_ticks=999, bid_qty=float("nan"), ask_ticks=1001, ask_qty="bad")  # type: ignore[arg-type]
    safe = guard.sanitize(weird, inventory=0, reference_mid_ticks=1000.0, drawdown_ticks=0.0)
    assert safe.bid_qty == 0 and safe.ask_qty == 0 and safe.bid_ticks is None and safe.ask_ticks is None

    # Post-only bump must not push ask_ticks outside price collar (max_price = 1010).
    edge = QuoteIntent(bid_ticks=1005, bid_qty=2, ask_ticks=1009, ask_qty=2)
    safe2 = guard.sanitize(edge, inventory=0, reference_mid_ticks=1000.0, drawdown_ticks=0.0, best_bid=1010, best_ask=1012)
    assert safe2.ask_ticks is None and safe2.ask_qty == 0


def test_html_report_escapes_xss_payloads(tmp_path: Path) -> None:
    evil_metric = AgentMetrics(
        agent_id="<script>alert('xss')</script>",
        episodes=1,
        mean_pnl_ticks=10.0,
        std_pnl_ticks=1.0,
        ci95_pnl_ticks=1.96,
        sharpe_episode=1.0,
        mean_step_sharpe=1.0,
        mean_max_drawdown_ticks=5.0,
        worst_drawdown_ticks=5.0,
        max_abs_inventory=2,
        rms_inventory=1.0,
        total_volume=10,
        mean_adverse_markout_5=0.1,
        p50_latency_us=10.0,
        p95_latency_us=15.0,
        p99_latency_us=20.0,
        steps_per_sec=1000.0,
        invariant_violations=0,
        stp_prevented=0,
        risk_stats=RiskAuditStats(),
    )
    out = tmp_path / "report.html"
    _render_html_report({"<img src=x onerror=alert(1)>": [evil_metric]}, [], out)
    content = out.read_text(encoding="utf-8")
    assert "<script>alert('xss')</script>" not in content
    assert "<img src=x onerror=alert(1)>" not in content
    assert "&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;" in content


def test_order_rejects_bool_and_empty_agent() -> None:
    with pytest.raises(ValueError):
        Order(1, "", Side.BID, 1000, 1, 1)
    with pytest.raises(ValueError):
        Order(1, "mm", Side.BID, 1000, True, 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Order(1, "mm", Side.BID, True, 1, 1)  # type: ignore[arg-type]
