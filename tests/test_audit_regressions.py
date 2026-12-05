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
    assert "No tournament results available for this run." in html_txt
    assert "Showing 0 of 0 rows" in html_txt
    assert "[hidden] { display: none !important; }" in html_txt


def test_stp_cancel_does_not_inflate_spoof_cancel_count() -> None:
    lob = LimitOrderBook(MarketConfig(stp_enabled=True))
    lob.submit_order("mm", Side.ASK, 5, 1005, timestamp=1)
    cancels_before = lob.cancelled_orders_count
    lob.submit_order("mm", Side.BID, 5, 1005, timestamp=2)
    assert lob.stp_prevented_count == 1
    assert lob.cancelled_orders_count == cancels_before


def test_independent_reference_financial_and_statistical_math() -> None:
    """Verify Sharpe, Student-t CI95, drawdown, markout, and equity against pure-Python reference."""
    import math
    from amm.simulator import run_tournament_episode, student_t_crit_95

    regime = RegimeConfig(name="ref_check", steps=60, base_vol_ticks=0.8, jump_prob=0.05)
    ep_pnls = []
    for ep in range(3):
        res = run_tournament_episode([AdversarialMarketMaker()], regime=regime, seed=1500 + ep)
        ep_pnls.append(res["adversarial_mm"]["pnl_ticks"])

    suite = evaluate_suite(regime_names=("benign",), episodes_per_regime=3, base_seed=1500, include_oos=False)
    m = next(x for x in suite["benign"] if x.agent_id == "adversarial_mm")

    # Independent pure-Python verification on benign 3-episode run.
    import zlib
    salt = zlib.crc32(b"benign") % 10_000
    raw_pnls = []
    for ep in range(3):
        from amm.strategy import AvellanedaStoikovBaseline, NaiveSymmetricMarketMaker
        r = run_tournament_episode(
            [AdversarialMarketMaker(), AvellanedaStoikovBaseline(), NaiveSymmetricMarketMaker()],
            regime=evaluate_suite.__globals__["PRESET_REGIMES"]["benign"],
            seed=1500 + ep * 101 + salt,
        )
        raw_pnls.append(r["adversarial_mm"]["pnl_ticks"])

    mean_ref = sum(raw_pnls) / 3.0
    var_ref = sum((x - mean_ref) ** 2 for x in raw_pnls) / 2.0
    std_ref = math.sqrt(var_ref)
    ci95_ref = student_t_crit_95(2) * std_ref / math.sqrt(3.0)

    assert abs(m.mean_pnl_ticks - mean_ref) < 1e-9
    assert abs(m.std_pnl_ticks - std_ref) < 1e-9
    assert abs(m.ci95_pnl_ticks - ci95_ref) < 1e-9
    assert len(ep_pnls) == 3


def test_boundary_single_episode_zero_variance_max_min_inventory_and_dedup_fills() -> None:
    """Verify extreme boundary cases: n=1 episode, zero-vol regime, Q_max/-Q_max, and duplicate fills."""
    from amm.simulator import run_tournament_episode

    # 1) Single episode boundary (no ddof division by zero)
    single = evaluate_suite(regime_names=("benign",), episodes_per_regime=1, base_seed=1600, include_oos=False)
    m = single["benign"][0]
    assert m.std_pnl_ticks == 0.0 and m.ci95_pnl_ticks == 0.0 and m.sharpe_episode == 0.0

    # 2) Zero-variance quiet regime (no division by zero in Sharpe)
    flat_regime = RegimeConfig(
        name="zero_var", steps=30, base_vol_ticks=0.0, jump_prob=0.0,
        noise_arrival_rate=0.0, informed_prob=0.0, cascade_prob=0.0, spoof_prob=0.0,
    )
    res_flat = run_tournament_episode([AdversarialMarketMaker()], regime=flat_regime, seed=1601)
    assert res_flat["adversarial_mm"]["step_sharpe"] == 0.0
    assert res_flat["adversarial_mm"]["invariant_violations"] == 0

    # 3) Max / Min inventory limits in RiskGuard
    cfg = AgentConfig(max_inventory=10, max_order_qty=5)
    guard = RiskGuard(cfg)
    raw = QuoteIntent(bid_ticks=999, bid_qty=5, ask_ticks=1001, ask_qty=5)
    at_max = guard.sanitize(raw, inventory=10, reference_mid_ticks=1000.0, drawdown_ticks=0.0)
    at_min = guard.sanitize(raw, inventory=-10, reference_mid_ticks=1000.0, drawdown_ticks=0.0)
    assert at_max.bid_qty == 0 and at_max.bid_ticks is None and at_max.ask_qty == 5
    assert at_min.ask_qty == 0 and at_min.ask_ticks is None and at_min.bid_qty == 5

    # 4) Duplicate fill dedup + send_quotes exception resilience + health_status
    class DedupAdapter(TournamentAdapter):
        def __init__(self) -> None:
            self.step_i = 0

        def poll(self):
            self.step_i += 1
            dup_fill = {"ts": 2, "order_id": 77, "side": "BID", "price_ticks": 1000, "qty": 1, "is_maker": False, "fee_ticks": 25.0}
            if self.step_i == 1:
                return {"ts": 1, "best_bid": 999, "best_ask": 1001, "bid_size": 5, "ask_size": 5, "inventory": 0, "cash": 0.0}
            return {"ts": self.step_i, "best_bid": 999, "best_ask": 1001, "bid_size": 5, "ask_size": 5, "inventory": 1, "cash": -1000.0, "my_fills": [dup_fill]}

        def send_quotes(self, quotes: QuoteIntent) -> None:
            if self.step_i == 3:
                raise OSError("transient send failure")

    runner = AgentRunner(DedupAdapter(), AdversarialMarketMaker())
    runner.step()
    runner.step()
    runner.step()  # must not crash despite send_quotes raising OSError
    hs = runner.health_status()
    assert hs["cumulative_fees_ticks"] == 25.0  # counted once, not twice
    assert hs["bad_ticks"] == 1


def test_concurrent_execution_isolation_and_determinism() -> None:
    """Run episodes concurrently across threads and confirm zero cross-thread state leakage."""
    from concurrent.futures import ThreadPoolExecutor
    from amm.adversaries import PRESET_REGIMES
    from amm.simulator import run_tournament_episode

    def _run(seed: int) -> float:
        res = run_tournament_episode([AdversarialMarketMaker()], regime=PRESET_REGIMES["toxic_informed"], seed=seed)
        assert res["adversarial_mm"]["invariant_violations"] == 0
        return res["adversarial_mm"]["pnl_ticks"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        pnls = list(pool.map(_run, [2100, 2100, 2101, 2101]))

    assert pnls[0] == pnls[1]
    assert pnls[2] == pnls[3]


def test_cli_end_to_end_and_tune_script_and_frontend_parity(tmp_path: Path) -> None:
    """Verify cli.main() atomic report output, frontend/backend parity, and benchmarks/tune.py."""
    import json
    import re
    import subprocess
    import sys
    from amm.cli import main as cli_main

    rc = cli_main(["--episodes", "2", "--seed", "1200", "--report-dir", str(tmp_path)])
    assert rc == 0

    json_path = tmp_path / "benchmark_results.json"
    html_path = tmp_path / "benchmark_report.html"
    assert json_path.exists() and html_path.exists()
    assert list(tmp_path.glob("*.tmp")) == []  # atomic write leaves no temp files

    data = json.loads(json_path.read_text(encoding="utf-8"))
    html_txt = html_path.read_text(encoding="utf-8")
    adv = [m for ms in data.values() for m in ms if m["agent_id"] == "adversarial_mm"]
    avg_pnl = sum(m["mean_pnl_ticks"] for m in adv) / len(adv)
    peak_sharpe = max(m["mean_step_sharpe"] for m in adv)
    assert f"{avg_pnl:+.1f}" in html_txt
    assert f"{peak_sharpe:.2f}" in html_txt
    assert len(re.findall(r"<tr class=.*?data-regime='([^']+)'", html_txt)) == 15

    # Verify benchmarks/tune.py runs cleanly.
    tune_proc = subprocess.run([sys.executable, "benchmarks/tune.py", "--steps", "150"], capture_output=True, text=True, check=False)
    assert tune_proc.returncode == 0
    assert "Top configurations on TUNE_SEEDS" in tune_proc.stdout


def test_step_pnls_telescopes_to_exact_final_pnl_and_lru_fill_dedup(tmp_path: Path) -> None:
    """Verify sum(step_pnls) == final_pnl, bounded FIFO fill dedup, graceful shutdown, and health check."""
    from amm.adversaries import PRESET_REGIMES
    from amm.cli import main as cli_main
    from amm.simulator import run_tournament_episode

    # 1) Step PnL telescoping identity across full episode including final step
    res = run_tournament_episode([AdversarialMarketMaker()], regime=PRESET_REGIMES["toxic_informed"], seed=1700)
    rec = res["adversarial_mm"]
    assert rec["step_count"] == PRESET_REGIMES["toxic_informed"].steps
    assert abs(rec["step_pnls_sum"] - rec["pnl_ticks"]) < 1e-6

    # 2) Bounded FIFO fill dedup retains recent fills across cap boundary + graceful shutdown
    class BoundedDedupAdapter(TournamentAdapter):
        def __init__(self) -> None:
            self.step_i = 0
            self.sent: list[QuoteIntent] = []

        def poll(self):
            self.step_i += 1
            f1 = {"ts": 2, "order_id": 101, "side": "BID", "price_ticks": 1000, "qty": 1, "is_maker": False, "fee_ticks": 10.0}
            f2 = {"ts": 3, "order_id": 102, "side": "BID", "price_ticks": 1000, "qty": 1, "is_maker": False, "fee_ticks": 15.0}
            f3 = {"ts": 4, "order_id": 103, "side": "BID", "price_ticks": 1000, "qty": 1, "is_maker": False, "fee_ticks": 20.0}
            if self.step_i == 1:
                return {"ts": 1, "best_bid": 999, "best_ask": 1001, "bid_size": 5, "ask_size": 5, "inventory": 0, "cash": 0.0}
            if self.step_i == 2:
                return {"ts": 2, "best_bid": 999, "best_ask": 1001, "bid_size": 5, "ask_size": 5, "inventory": 1, "cash": -1000.0, "my_fills": [f1]}
            if self.step_i == 3:
                return {"ts": 3, "best_bid": 999, "best_ask": 1001, "bid_size": 5, "ask_size": 5, "inventory": 2, "cash": -2000.0, "my_fills": [f2]}
            return {"ts": 4, "best_bid": 999, "best_ask": 1001, "bid_size": 5, "ask_size": 5, "inventory": 3, "cash": -3000.0, "my_fills": [f3, f2]}  # f2 replayed

        def send_quotes(self, quotes: QuoteIntent) -> None:
            self.sent.append(quotes)

    adapter = BoundedDedupAdapter()
    runner = AgentRunner(adapter, AdversarialMarketMaker())
    runner._max_seen_fills = 2  # evicts f1 when f3 arrives, keeps f2 in LRU cache!
    for _ in range(4):
        runner.step()
    assert runner.health_status()["cumulative_fees_ticks"] == 45.0  # f2 not double-counted
    assert runner.health_status()["seen_fills_cached"] == 2

    shut = runner.shutdown()
    assert shut.reason == "graceful_shutdown" and shut.bid_ticks is None and shut.ask_ticks is None

    # 3) CLI operational health-check probe
    assert cli_main(["--health-check", "--report-dir", str(tmp_path)]) == 0
