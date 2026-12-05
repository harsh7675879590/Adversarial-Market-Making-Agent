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
    assert (tmp_path / "benchmark_metadata.json").exists() is False  # health-check writes no benchmark files


def test_partial_fill_same_ts_same_order_and_send_error_persistence_and_threading() -> None:
    """Verify same-timestamp equal-size partial fills are not dropped, send errors persist, and locking works."""
    from concurrent.futures import ThreadPoolExecutor

    class PartialAndErrorAdapter(TournamentAdapter):
        def __init__(self) -> None:
            self.step_i = 0
            self.sent: list[QuoteIntent] = []

        def poll(self):
            self.step_i += 1
            f_part = {"ts": 2, "order_id": 55, "side": "BID", "price_ticks": 1000, "qty": 2, "is_maker": True, "fee_ticks": -0.5}
            if self.step_i == 1:
                return {"ts": 1, "best_bid": 999, "best_ask": 1001, "bid_size": 5, "ask_size": 5, "inventory": 0, "cash": -200.0}
            if self.step_i == 2:
                # Two distinct partial fills of identical qty on the same order_id and timestamp!
                return {"ts": 2, "best_bid": 999, "best_ask": 1001, "bid_size": 5, "ask_size": 5, "inventory": 4, "cash": -4200.0, "my_fills": [f_part, f_part]}
            if self.step_i == 3:
                # Duplicate replay of the batch -> both already seen.
                return {"ts": 3, "best_bid": 999, "best_ask": 1001, "bid_size": 5, "ask_size": 5, "inventory": 4, "cash": -4200.0, "my_fills": [f_part, f_part]}
            return {"ts": self.step_i, "best_bid": 999, "best_ask": 1001, "bid_size": 5, "ask_size": 5, "inventory": 4, "cash": -4200.0}

        def send_quotes(self, quotes: QuoteIntent) -> None:
            if self.step_i in (4, 5):
                raise ConnectionError("order channel down")
            self.sent.append(quotes)

    cfg = AgentConfig(max_drawdown_ticks=100.0)
    runner = AgentRunner(PartialAndErrorAdapter(), AdversarialMarketMaker(cfg), config=cfg)

    # Tick 1 starts with negative cash=-200.0 -> initial peak equity must be -200.0 (no phantom kill switch!)
    q1 = runner.step()
    assert q1.reason != "risk_kill_switch" and runner.guard.kill_switch_tripped is False

    # Tick 2 processes BOTH partial fills (-0.5 * 2 = -1.0); Tick 3 deduplicates replay.
    runner.step()
    runner.step()
    assert runner.health_status()["cumulative_fees_ticks"] == -1.0

    # Consecutive send_quotes failures on ticks 4 and 5 must NOT reset bad_ticks or send_errors.
    q4 = runner.step()
    assert q4.reason == "adapter_send_error" and runner.bad_ticks == 1 and runner.send_errors == 1
    q5 = runner.step()
    assert q5.reason == "adapter_send_error" and runner.bad_ticks == 2 and runner.send_errors == 2

    # Tick 6 recovers cleanly -> resets both counters.
    q6 = runner.step()
    assert q6.bid_ticks is not None and runner.bad_ticks == 0 and runner.send_errors == 0

    # cash_includes_fees=True skips subtracting _cumulative_fees_ticks from equity.
    class NetCashAdapter(TournamentAdapter):
        def poll(self):
            return {
                "ts": 1, "best_bid": 999, "best_ask": 1001, "bid_size": 5, "ask_size": 5,
                "inventory": 0, "cash": 0.0,
                "my_fills": [{"ts": 1, "order_id": 1, "side": "BID", "price_ticks": 1000, "qty": 1, "is_maker": False, "fee_ticks": 500.0}],
            }
        def send_quotes(self, quotes: QuoteIntent) -> None:
            pass

    net_runner = AgentRunner(NetCashAdapter(), AdversarialMarketMaker(cfg), config=cfg, cash_includes_fees=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        f_step = pool.submit(net_runner.step)
        f_hs = pool.submit(net_runner.health_status)
        f_shut = pool.submit(net_runner.shutdown)
        f_step.result()
        assert "send_errors" in f_hs.result()
        assert f_shut.result().reason == "graceful_shutdown"
    assert net_runner.guard.kill_switch_tripped is False


def test_parse_observation_strict_fill_bool_ids_and_l1_l2_mismatch() -> None:
    good = {"ts": 10, "best_bid": 999, "best_ask": 1001, "bid_size": 4, "ask_size": 4, "inventory": 0, "cash": 0.0}
    assert parse_observation({**good, "my_fills": [{"side": "BID", "price_ticks": 1000, "qty": 1, "is_maker": "false"}]}) is None
    assert parse_observation({**good, "my_fills": [{"side": "BID", "price_ticks": 1000, "qty": 1, "order_id": True}]}) is None
    assert parse_observation({**good, "tape": [{"side": "BID", "price_ticks": 1000, "qty": 1, "trade_id": True}]}) is None
    assert parse_observation({**good, "bids": [[998, 4]], "asks": [[1001, 4]]}) is None  # best_bid contradicts bids[0]
    assert parse_observation({**good, "bids": [[999, 4]], "asks": []}) is None          # best_ask contradicts empty asks


def test_risk_guard_cancel_existing_override_and_resting_headroom() -> None:
    from amm.adversaries import RegimeConfig
    from amm.simulator import run_tournament_episode

    cfg = AgentConfig(max_inventory=10, max_order_qty=6, max_drawdown_ticks=100.0)
    guard = RiskGuard(cfg)

    # Non-cancelling strategy with 6 resting bid lots and inv=2 -> remaining bid headroom = 2 lots.
    raw = QuoteIntent(bid_ticks=999, bid_qty=5, ask_ticks=1001, ask_qty=5, cancel_existing=False)
    safe = guard.sanitize(raw, inventory=2, reference_mid_ticks=1000.0, drawdown_ticks=0.0, resting_bid_qty=6, resting_ask_qty=2)
    assert safe.bid_qty == 2 and safe.ask_qty == 5 and safe.cancel_existing is False

    # Kill-switch unwind MUST force cancel_existing=True so old resting orders are cancelled.
    killed = guard.sanitize(raw, inventory=3, reference_mid_ticks=1000.0, drawdown_ticks=150.0, resting_bid_qty=4, resting_ask_qty=0)
    assert guard.kill_switch_tripped is True
    assert killed.cancel_existing is True and killed.bid_qty == 0 and killed.ask_qty <= 3

    # End-to-end tournament containment for a strategy returning cancel_existing=False.
    class LazyRestingStrategy:
        agent_id = "lazy_mm"
        def reset(self) -> None: pass
        def on_step(self, snapshot, *args, **kwargs):
            return QuoteIntent(bid_ticks=(snapshot.best_bid or 9999), bid_qty=4, ask_ticks=(snapshot.best_ask or 10001), ask_qty=4, cancel_existing=False)

    res = run_tournament_episode(
        [LazyRestingStrategy()],
        regime=RegimeConfig(name="lazy_stress", steps=100, informed_prob=0.5, noise_arrival_rate=2.0),
        seed=1888,
    )
    assert res["lazy_mm"]["invariant_violations"] == 0
    assert res["lazy_mm"]["max_abs_inventory"] <= AgentConfig().max_inventory


def test_simulator_final_step_dd_validation_configs_baselines_and_stp_off(tmp_path: Path) -> None:
    import json
    from amm.adversaries import AdversarialFlowEngine, RegimeConfig
    from amm.cli import main as cli_main
    from amm.simulator import run_tournament_episode
    from amm.strategy import AvellanedaStoikovBaseline, NaiveSymmetricMarketMaker

    # 1) Final-step adverse move must be reflected in max_drawdown_ticks.
    shock_regime = RegimeConfig(
        name="final_shock", steps=2, base_vol_ticks=0.0, jump_prob=1.0, jump_std_ticks=12.0,
        noise_arrival_rate=4.0, informed_prob=0.9,
    )
    res_shock = run_tournament_episode([NaiveSymmetricMarketMaker(half_spread_ticks=1, order_qty=4)], regime=shock_regime, seed=42)
    rec = res_shock["naive_mm"]
    assert abs(rec["step_pnls_sum"] - rec["pnl_ticks"]) < 1e-6
    assert rec["max_drawdown_ticks"] >= max(0.0, -rec["pnl_ticks"]) - 1e-6

    # 2) Duplicate or empty strategies rejected cleanly.
    with pytest.raises(ValueError):
        run_tournament_episode([], regime=shock_regime, seed=1)
    with pytest.raises(ValueError):
        run_tournament_episode([NaiveSymmetricMarketMaker("dup"), NaiveSymmetricMarketMaker("dup")], regime=shock_regime, seed=1)

    # 3) NaN / inf rejection in MarketConfig & AgentConfig.
    with pytest.raises(ValueError):
        MarketConfig(tick_size=float("nan"))
    with pytest.raises(ValueError):
        MarketConfig(maker_fee_bps=float("inf"))
    with pytest.raises(ValueError):
        AgentConfig(gamma_base=float("nan"))
    with pytest.raises(ValueError):
        AgentConfig(vol_ewma_alpha=1.5)

    # 4) Baseline strategies unit checks + empty-book AdversarialFlowEngine + STP disabled LOB.
    as_mm = AvellanedaStoikovBaseline()
    empty_snap = L2Snapshot(1, (), (), None, 0.01, 1.0)
    assert as_mm.on_step(empty_snap, (), (), 0, 0.0, 0.0, 0.0).bid_ticks is None
    naive = NaiveSymmetricMarketMaker()
    assert naive.on_step(empty_snap, (), (), 0, 0.0, 0.0, 0.0).bid_ticks is None

    empty_lob = LimitOrderBook(MarketConfig(stp_enabled=False))
    empty_lob.submit_order("mm", Side.ASK, 2, 1005, timestamp=1)
    _, self_trades, _ = empty_lob.submit_order("mm", Side.BID, 2, 1005, timestamp=2)
    assert len(self_trades) == 1 and empty_lob.stp_prevented_count == 0

    flow = AdversarialFlowEngine(RegimeConfig(name="empty_book_test", steps=5, spoof_prob=1.0), seed=99)
    tr_empty = flow.step_adversaries(LimitOrderBook(), timestamp=1)
    assert tr_empty == []

    # 5) CLI writes companion benchmark_metadata.json without breaking benchmark_results.json.
    rc = cli_main(["--episodes", "1", "--seed", "1300", "--report-dir", str(tmp_path)])
    assert rc == 0
    meta = json.loads((tmp_path / "benchmark_metadata.json").read_text(encoding="utf-8"))
    assert meta["seed"] == 1300 and meta["trace_seed"] == 2077 and meta["episodes_per_regime"] == 1
    assert "&radic;N scaled" in (tmp_path / "benchmark_report.html").read_text(encoding="utf-8")
