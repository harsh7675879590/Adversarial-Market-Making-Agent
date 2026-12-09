"""Multi-episode simulation harness, metrics engine, and head-to-head tournament runner."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import time
import zlib
import numpy as np

from amm.adversaries import AdversarialFlowEngine, PRESET_REGIMES, RegimeConfig, make_out_of_sample_regime
from amm.lob import LimitOrderBook
from amm.risk import RiskAuditStats, RiskGuard
from amm.strategy import AdversarialMarketMaker, AvellanedaStoikovBaseline, NaiveSymmetricMarketMaker
from amm.types import AgentConfig, Fill, MarketConfig, MarketMakerStrategy, Side, Trade


TUNE_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
EVAL_BASE_SEED: int = 1000

_T_CRIT_95_TABLE: dict[int, float] = {
    1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582,
    6: 2.446912, 7: 2.364624, 8: 2.306004, 9: 2.262157, 10: 2.228139,
    11: 2.200985, 12: 2.178813, 13: 2.160369, 14: 2.144787, 15: 2.131450,
}


def student_t_crit_95(df: int) -> float:
    """Two-sided 95% Student-t critical value for degrees of freedom df >= 1."""
    if df < 1:
        return 0.0
    if df in _T_CRIT_95_TABLE:
        return _T_CRIT_95_TABLE[df]
    z = 1.959963984540054
    z3 = z * z * z
    z5 = z3 * z * z
    return z + (z3 + z) / (4.0 * df) + (5.0 * z5 + 16.0 * z3 + 3.0 * z) / (96.0 * df * df)


@dataclass(frozen=True, slots=True)
class AgentMetrics:
    """Quantitative performance and safety invariant summary for one agent."""

    agent_id: str
    episodes: int
    mean_pnl_ticks: float
    std_pnl_ticks: float
    ci95_pnl_ticks: float
    sharpe_episode: float
    mean_step_sharpe: float
    mean_max_drawdown_ticks: float
    worst_drawdown_ticks: float
    max_abs_inventory: int
    rms_inventory: float
    total_volume: int
    mean_adverse_markout_5: float
    p50_latency_us: float
    p95_latency_us: float
    p99_latency_us: float
    steps_per_sec: float
    invariant_violations: int
    stp_prevented: int
    risk_stats: RiskAuditStats


@dataclass(slots=True)
class _EpisodeState:
    strategy: MarketMakerStrategy
    guard: RiskGuard
    peak_equity: float = 0.0
    max_drawdown: float = 0.0
    max_abs_inv: int = 0
    inv_sq_sum: float = 0.0
    step_pnls: list[float] | None = None
    prev_equity: float = 0.0
    recent_fills: list[Fill] | None = None
    pending_markouts: deque[tuple[int, Side, int, int]] | None = None
    markout_sum: float = 0.0
    markout_qty: int = 0
    quoted_qty: int = 0
    latencies_ns: list[int] | None = None
    invariant_violations: int = 0

    def __post_init__(self) -> None:
        self.step_pnls = []
        self.recent_fills = []
        self.pending_markouts = deque()
        self.latencies_ns = []


def run_tournament_episode(
    strategies: list[MarketMakerStrategy],
    regime: RegimeConfig,
    seed: int,
    market_config: MarketConfig | None = None,
    agent_config: AgentConfig | None = None,
    check_invariants: bool = True,
) -> dict[str, dict]:
    """Run one deterministic episode with one or multiple competing MMs on a shared LOB."""
    return run_regime_switching_episode(
        strategies=strategies,
        schedule=(regime,),
        seed=seed,
        market_config=market_config,
        agent_config=agent_config,
        check_invariants=check_invariants,
    )


def run_regime_switching_episode(
    strategies: list[MarketMakerStrategy],
    schedule: tuple[RegimeConfig, ...] | list[RegimeConfig],
    seed: int,
    market_config: MarketConfig | None = None,
    agent_config: AgentConfig | None = None,
    check_invariants: bool = True,
) -> dict[str, dict]:
    """Run one deterministic episode across a sequence of ordered market regimes on a shared LOB."""
    if not strategies:
        raise ValueError("strategies must not be empty")
    if not schedule:
        raise ValueError("schedule must not be empty")
    mcfg = market_config or MarketConfig()
    acfg = agent_config or AgentConfig()
    lob = LimitOrderBook(mcfg)
    flow = AdversarialFlowEngine(schedule[0], seed=seed, initial_mid_ticks=mcfg.initial_mid_ticks)

    states: dict[str, _EpisodeState] = {}
    for strat in strategies:
        aid = strat.agent_id
        if not aid:
            raise ValueError("Strategy agent_id must be non-empty")
        if aid in states:
            raise ValueError(f"Duplicate strategy agent_id in tournament: {aid!r}")
        strat.reset()
        guard = RiskGuard(
            AgentConfig(
                agent_id=aid,
                max_inventory=acfg.max_inventory,
                base_order_qty=acfg.base_order_qty,
                max_order_qty=acfg.max_order_qty,
                max_drawdown_ticks=acfg.max_drawdown_ticks,
                price_collar_ticks=acfg.price_collar_ticks,
            )
        )
        states[aid] = _EpisodeState(strategy=strat, guard=guard)

    # Precompute cumulative phase switch steps: {switch_start_t: RegimeConfig}
    total_steps = sum(r.steps for r in schedule)
    phase_switches: dict[int, RegimeConfig] = {}
    cursor = 1
    for idx, reg in enumerate(schedule):
        if idx > 0:
            phase_switches[cursor] = reg
        cursor += reg.steps

    recent_trades: list[Trade] = []
    # Seed initial outer book at t=0.
    flow.replenish_outer_liquidity(lob, timestamp=0)

    for t in range(1, total_steps + 1):
        if t in phase_switches:
            flow.set_regime(phase_switches[t])
        flow.step_fundamental()
        flow.replenish_outer_liquidity(lob, timestamp=t)

        snap = lob.snapshot(timestamp=t)
        mid_now = snap.mid_ticks or float(mcfg.initial_mid_ticks)
        c2t = lob.cancelled_orders_count / float(max(1, lob.trade_count))

        for strat in strategies:
            aid = strat.agent_id
            st = states[aid]
            ledger = lob.get_ledger(aid)
            eq = ledger.equity_ticks(mid_now)
            st.peak_equity = max(st.peak_equity, eq)
            dd = max(0.0, st.peak_equity - eq)
            st.max_drawdown = max(st.max_drawdown, dd)

            step_ret = eq - st.prev_equity
            if t > 1:
                st.step_pnls.append(step_ret)
            st.prev_equity = eq

            # Evaluate 5-step post-fill markouts for execution quality analytics.
            while st.pending_markouts and st.pending_markouts[0][0] <= t:
                _, m_side, m_px, m_qty = st.pending_markouts.popleft()
                st.markout_sum += m_side.sign * (mid_now - m_px) * m_qty
                st.markout_qty += m_qty

            t0 = time.perf_counter_ns()
            raw_intent = strat.on_step(
                snapshot=snap,
                recent_trades=tuple(recent_trades),
                recent_fills=tuple(st.recent_fills),
                inventory=ledger.inventory,
                equity_ticks=eq,
                drawdown_ticks=dd,
                cancel_to_trade_ratio=c2t,
            )
            resting_bid_qty = 0
            resting_ask_qty = 0
            if not raw_intent.cancel_existing:
                for ro in lob.resting_orders_for_agent(aid):
                    if ro.side is Side.BID:
                        resting_bid_qty += ro.qty
                    else:
                        resting_ask_qty += ro.qty
            intent = st.guard.sanitize(
                raw_intent,
                inventory=ledger.inventory,
                reference_mid_ticks=mid_now,
                drawdown_ticks=dd,
                best_bid=snap.best_bid,
                best_ask=snap.best_ask,
                resting_bid_qty=resting_bid_qty,
                resting_ask_qty=resting_ask_qty,
            )
            t1 = time.perf_counter_ns()
            st.latencies_ns.append(t1 - t0)
            st.recent_fills.clear()

            if intent.cancel_existing:
                lob.cancel_agent_orders(aid)

            # Invariant check on sanitized quote + remaining resting exposure before submission.
            if check_invariants:
                open_bid = 0 if intent.cancel_existing else resting_bid_qty
                open_ask = 0 if intent.cancel_existing else resting_ask_qty
                if (
                    intent.bid_ticks is not None
                    and intent.ask_ticks is not None
                    and intent.bid_ticks >= intent.ask_ticks
                ):
                    st.invariant_violations += 1
                if ledger.inventory + open_bid + intent.bid_qty > acfg.max_inventory:
                    st.invariant_violations += 1
                if ledger.inventory - open_ask - intent.ask_qty < -acfg.max_inventory:
                    st.invariant_violations += 1

            step_trades: list[Trade] = []
            if intent.bid_ticks is not None and intent.bid_qty > 0:
                st.quoted_qty += intent.bid_qty
                _, tr, fills = lob.submit_order(aid, Side.BID, intent.bid_qty, intent.bid_ticks, t)
                step_trades.extend(tr)
                _dispatch_fills(fills, states, t)
            if intent.ask_ticks is not None and intent.ask_qty > 0:
                st.quoted_qty += intent.ask_qty
                _, tr, fills = lob.submit_order(aid, Side.ASK, intent.ask_qty, intent.ask_ticks, t)
                step_trades.extend(tr)
                _dispatch_fills(fills, states, t)

        # Opposing adversarial agents interact with the updated book.
        adv_trades = flow.step_adversaries(lob, timestamp=t)
        recent_trades = adv_trades

        # Post-step fill recording for trades created by adversaries against MM quotes.
        for tr in adv_trades:
            if tr.maker_id in states:
                fee = tr.price_ticks * tr.qty * (mcfg.maker_fee_bps / 10_000.0)
                maker_side = tr.aggressor_side.opposite
                fill = Fill(
                    timestamp=t,
                    order_id=tr.maker_order_id,
                    side=maker_side,
                    price_ticks=tr.price_ticks,
                    qty=tr.qty,
                    is_maker=True,
                    fee_ticks=fee,
                )
                st = states[tr.maker_id]
                st.recent_fills.append(fill)
                st.pending_markouts.append((t + 5, maker_side, tr.price_ticks, tr.qty))

            if check_invariants and tr.maker_id == tr.taker_id:
                if tr.maker_id in states:
                    states[tr.maker_id].invariant_violations += 1

        if check_invariants:
            lob.assert_book_uncrossed()
            # Zero-sum conservation across ALL market participants (cash & inventory).
            total_inv = sum(lg.inventory for lg in lob._ledgers.values())
            total_cash = sum(lg.cash_ticks for lg in lob._ledgers.values())
            if total_inv != 0 or abs(total_cash) > 1e-6:
                for st in states.values():
                    st.invariant_violations += 1
            for aid, st in states.items():
                ledger = lob.get_ledger(aid)
                inv = ledger.inventory
                st.max_abs_inv = max(st.max_abs_inv, abs(inv))
                st.inv_sq_sum += inv * inv
                if abs(inv) > acfg.max_inventory:
                    st.invariant_violations += 1
                # Accounting identity invariant: Equity == Cash + Inv*Mark - Fees
                mark = lob.mid_ticks()
                expected_eq = ledger.cash_ticks + ledger.inventory * mark - ledger.fees_paid_ticks
                if abs(ledger.equity_ticks(mark) - expected_eq) > 1e-9:
                    st.invariant_violations += 1
        else:
            for aid, st in states.items():
                inv = lob.get_ledger(aid).inventory
                st.max_abs_inv = max(st.max_abs_inv, abs(inv))
                st.inv_sq_sum += inv * inv

    final_mark = lob.mid_ticks()
    results: dict[str, dict] = {}
    for aid, st in states.items():
        ledger = lob.get_ledger(aid)
        final_pnl = ledger.equity_ticks(final_mark)
        st.peak_equity = max(st.peak_equity, final_pnl)
        st.max_drawdown = max(st.max_drawdown, max(0.0, st.peak_equity - final_pnl))
        # Record final step's post-adversary execution + mark return so sum(step_pnls) == final_pnl.
        st.step_pnls.append(final_pnl - st.prev_equity)
        step_arr = np.asarray(st.step_pnls, dtype=np.float64)
        step_std = float(np.std(step_arr, ddof=1)) if len(step_arr) > 1 else 0.0
        step_sharpe = (
            float(np.mean(step_arr) / step_std * math.sqrt(len(step_arr)))
            if step_std > 1e-12
            else 0.0
        )
        results[aid] = {
            "pnl_ticks": final_pnl,
            "step_pnls_sum": float(np.sum(step_arr)),
            "step_count": len(st.step_pnls),
            "step_sharpe": step_sharpe,
            "max_drawdown_ticks": st.max_drawdown,
            "max_abs_inventory": st.max_abs_inv,
            "rms_inventory": math.sqrt(st.inv_sq_sum / float(max(1, total_steps))),
            "volume": ledger.volume_traded,
            "quoted_qty": st.quoted_qty,
            "fill_rate": (ledger.volume_traded / float(st.quoted_qty)) if st.quoted_qty > 0 else 0.0,
            "maker_fill_ratio": (
                ledger.maker_fills / float(ledger.maker_fills + ledger.taker_fills)
                if (ledger.maker_fills + ledger.taker_fills) > 0
                else 1.0
            ),
            "fees_paid_ticks": ledger.fees_paid_ticks,
            "strategy_switches": (
                int(st.strategy.supervisory_diagnostics()["strategy_switches"])
                if hasattr(st.strategy, "supervisory_diagnostics")
                else 0
            ),
            "mean_markout_5": (st.markout_sum / st.markout_qty) if st.markout_qty > 0 else 0.0,
            "latencies_ns": st.latencies_ns,
            "invariant_violations": st.invariant_violations,
            "stp_prevented": lob.stp_prevented_count,
            "risk_stats": st.guard.stats,
        }
    return results


def _dispatch_fills(fills_by_agent: dict[str, list[Fill]], states: dict[str, _EpisodeState], t: int) -> None:
    for aid, flist in fills_by_agent.items():
        st = states.get(aid)
        if st is not None:
            st.recent_fills.extend(flist)
            for f in flist:
                st.pending_markouts.append((t + 5, f.side, f.price_ticks, f.qty))


def evaluate_suite(
    regime_names: tuple[str, ...] = ("benign", "toxic_informed", "flash_crash", "spoofing"),
    episodes_per_regime: int = 8,
    base_seed: int = EVAL_BASE_SEED,
    include_oos: bool = True,
) -> dict[str, list[AgentMetrics]]:
    """Evaluate Adversarial MM vs Pure A-S vs Naive MM across isolated & tournament suites."""
    if episodes_per_regime < 1:
        raise ValueError(f"episodes_per_regime must be >= 1, got {episodes_per_regime}")
    if base_seed < 0:
        raise ValueError(f"base_seed must be >= 0, got {base_seed}")
    acfg = AgentConfig()
    mcfg = MarketConfig()
    output: dict[str, list[AgentMetrics]] = {}
    eval_seeds_used: set[int] = set()

    regimes: list[RegimeConfig] = [PRESET_REGIMES[r] for r in regime_names]
    if include_oos:
        regimes.append(make_out_of_sample_regime(seed=base_seed + 999, steps=1200))

    for regime in regimes:
        ep_records: dict[str, list[dict]] = {}
        t_start = time.perf_counter()

        for ep in range(episodes_per_regime):
            regime_salt = zlib.crc32(regime.name.encode("utf-8")) % 10_000
            seed = base_seed + ep * 101 + regime_salt
            if seed in TUNE_SEEDS:
                raise ValueError(f"Eval seed {seed} overlaps TUNE_SEEDS {TUNE_SEEDS}")
            if seed in eval_seeds_used:
                raise ValueError(f"Seed collision detected in evaluate_suite for regime={regime.name!r}: {seed}")
            eval_seeds_used.add(seed)
            # Compete head-to-head on the same shared order book for fair comparison.
            strats: list[MarketMakerStrategy] = [
                AdversarialMarketMaker(AgentConfig(agent_id="adversarial_mm")),
                AvellanedaStoikovBaseline(AgentConfig(agent_id="pure_as_mm")),
                NaiveSymmetricMarketMaker(agent_id="naive_mm"),
            ]
            res = run_tournament_episode(
                strategies=strats,
                regime=regime,
                seed=seed,
                market_config=mcfg,
                agent_config=acfg,
            )
            for aid, rec in res.items():
                ep_records.setdefault(aid, []).append(rec)

        wall_s = max(1e-6, time.perf_counter() - t_start)
        total_steps = episodes_per_regime * regime.steps
        metrics_list: list[AgentMetrics] = []

        for aid, recs in ep_records.items():
            pnls = np.array([r["pnl_ticks"] for r in recs], dtype=np.float64)
            dds = np.array([r["max_drawdown_ticks"] for r in recs], dtype=np.float64)
            step_sharpes = np.array([r["step_sharpe"] for r in recs], dtype=np.float64)
            all_lat_us = np.concatenate([np.array(r["latencies_ns"], dtype=np.float64) for r in recs]) / 1000.0

            pnl_std = float(np.std(pnls, ddof=1)) if len(pnls) > 1 else 0.0
            ci95 = (
                student_t_crit_95(len(pnls) - 1) * pnl_std / math.sqrt(len(pnls))
                if len(pnls) > 1
                else 0.0
            )
            ep_sharpe = float(np.mean(pnls) / pnl_std) if pnl_std > 1e-12 else 0.0

            agg_risk = RiskAuditStats(
                inventory_clamps=sum(r["risk_stats"].inventory_clamps for r in recs),
                crossed_quote_fixes=sum(r["risk_stats"].crossed_quote_fixes for r in recs),
                collar_clamps=sum(r["risk_stats"].collar_clamps for r in recs),
                post_only_clamps=sum(r["risk_stats"].post_only_clamps for r in recs),
                invalid_price_drops=sum(r["risk_stats"].invalid_price_drops for r in recs),
                kill_switch_activations=sum(r["risk_stats"].kill_switch_activations for r in recs),
            )

            metrics_list.append(
                AgentMetrics(
                    agent_id=aid,
                    episodes=episodes_per_regime,
                    mean_pnl_ticks=float(np.mean(pnls)),
                    std_pnl_ticks=pnl_std,
                    ci95_pnl_ticks=ci95,
                    sharpe_episode=ep_sharpe,
                    mean_step_sharpe=float(np.mean(step_sharpes)),
                    mean_max_drawdown_ticks=float(np.mean(dds)),
                    worst_drawdown_ticks=float(np.max(dds)),
                    max_abs_inventory=max(r["max_abs_inventory"] for r in recs),
                    rms_inventory=float(np.mean([r["rms_inventory"] for r in recs])),
                    total_volume=sum(r["volume"] for r in recs),
                    mean_adverse_markout_5=float(np.mean([r["mean_markout_5"] for r in recs])),
                    p50_latency_us=float(np.percentile(all_lat_us, 50)),
                    p95_latency_us=float(np.percentile(all_lat_us, 95)),
                    p99_latency_us=float(np.percentile(all_lat_us, 99)),
                    steps_per_sec=total_steps / wall_s,
                    invariant_violations=sum(r["invariant_violations"] for r in recs),
                    stp_prevented=sum(r["stp_prevented"] for r in recs),
                    risk_stats=agg_risk,
                )
            )
        output[regime.name] = metrics_list
    return output
