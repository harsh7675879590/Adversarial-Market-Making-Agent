"""Controlled 4-Way Backtest Benchmark & Performance/Memory Profiler (Stages 6 / Phases 8-9).

Compares under identical shared-LOB conditions across disjoint evaluation seeds:
  1. NaiveSymmetricMarketMaker (`naive_mm`)
  2. AvellanedaStoikovBaseline (`pure_as_mm`)
  3. Original AdversarialMarketMaker (`adversarial_mm`)
  4. AgenticMarketMaker (`agentic_bandit_mm` / `hybrid_rule_mm`)
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import math
from pathlib import Path
import pstats
import time
import tracemalloc
from typing import Any
import numpy as np

from amm.adversaries import PRESET_REGIMES, RegimeConfig, make_out_of_sample_regime
from amm.bandit import LinUCBStrategyBandit
from amm.cli import _atomic_write_text
from amm.hybrid import AgenticMarketMaker, default_regime_switch_schedule
from amm.simulator import EVAL_BASE_SEED, run_regime_switching_episode, student_t_crit_95
from amm.strategy import AdversarialMarketMaker, AvellanedaStoikovBaseline, NaiveSymmetricMarketMaker
from amm.types import AgentConfig


def run_controlled_4way_benchmark(
    *,
    episodes: int = 8,
    base_seed: int = EVAL_BASE_SEED + 1000,
    checkpoint_path: Path = Path("checkpoints/contextual_bandit.json"),
    out_json: Path = Path("reports/benchmark_4way.json"),
    decision_log_out: Path = Path("reports/agent_decision_log.json"),
) -> dict[str, Any]:
    """Run controlled multi-seed 4-way (+ rule hybrid comparator) across all suites."""
    if base_seed < EVAL_BASE_SEED:
        raise ValueError(f"Evaluation seed must be >= EVAL_BASE_SEED ({EVAL_BASE_SEED})")
    bandit = LinUCBStrategyBandit.load_checkpoint(checkpoint_path) if checkpoint_path.exists() else None

    suites: dict[str, tuple[RegimeConfig, ...]] = {
        "benign": (PRESET_REGIMES["benign"],),
        "toxic_informed": (PRESET_REGIMES["toxic_informed"],),
        "flash_crash": (PRESET_REGIMES["flash_crash"],),
        "spoofing": (PRESET_REGIMES["spoofing"],),
        "dynamic_4phase": default_regime_switch_schedule(steps_per_phase=300),
        "oos_stress_2025": (make_out_of_sample_regime(seed=base_seed + 25, steps=1200),),
    }

    report: dict[str, Any] = {
        "base_seed": base_seed,
        "episodes_per_suite": episodes,
        "checkpoint_loaded": bandit is not None,
        "suites": {},
    }
    sample_decision_mm: AgenticMarketMaker | None = None

    for sname, schedule in suites.items():
        t_start = time.perf_counter()
        records_by_agent: dict[str, list[dict[str, Any]]] = {}
        total_steps = sum(r.steps for r in schedule) * episodes

        for ep in range(episodes):
            seed = base_seed + ep * 53 + sum(ord(c) for c in sname)
            mm_agentic = AgenticMarketMaker(
                AgentConfig(agent_id="agentic_mm"),
                review_interval=100,
                bandit=bandit,
                freeze_learning=True,
            )
            mm_rule = AgenticMarketMaker(
                AgentConfig(agent_id="hybrid_rule_mm"),
                review_interval=100,
                freeze_learning=True,
            )
            strats = [
                mm_agentic,
                mm_rule,
                AdversarialMarketMaker(AgentConfig(agent_id="adversarial_mm")),
                AvellanedaStoikovBaseline(AgentConfig(agent_id="pure_as_mm")),
                NaiveSymmetricMarketMaker(agent_id="naive_mm"),
            ]
            res = run_regime_switching_episode(strats, schedule=schedule, seed=seed)
            for aid, rec in res.items():
                records_by_agent.setdefault(aid, []).append(rec)
            if sname == "dynamic_4phase" and ep == 0:
                sample_decision_mm = mm_agentic

        wall_s = max(1e-6, time.perf_counter() - t_start)
        suite_out: dict[str, Any] = {
            "wall_seconds": round(wall_s, 3),
            "steps_per_sec": round(total_steps / wall_s, 1),
            "agents": {},
        }

        for aid, recs in records_by_agent.items():
            pnls = np.array([r["pnl_ticks"] for r in recs], dtype=np.float64)
            dds = np.array([r["max_drawdown_ticks"] for r in recs], dtype=np.float64)
            sharpes = np.array([r["step_sharpe"] for r in recs], dtype=np.float64)
            all_lat_us = np.concatenate([np.array(r["latencies_ns"], dtype=np.float64) for r in recs]) / 1000.0
            pnl_std = float(np.std(pnls, ddof=1)) if len(pnls) > 1 else 0.0
            ci95 = student_t_crit_95(len(pnls) - 1) * pnl_std / math.sqrt(len(pnls)) if len(pnls) > 1 else 0.0

            suite_out["agents"][aid] = {
                "episodes": episodes,
                "total_pnl_ticks": round(float(np.sum(pnls)), 2),
                "mean_pnl_ticks": round(float(np.mean(pnls)), 2),
                "std_pnl_ticks": round(pnl_std, 2),
                "ci95_pnl_ticks": round(ci95, 2),
                "mean_step_sharpe": round(float(np.mean(sharpes)), 3),
                "mean_max_drawdown_ticks": round(float(np.mean(dds)), 2),
                "worst_drawdown_ticks": round(float(np.max(dds)), 2),
                "max_abs_inventory": int(max(r["max_abs_inventory"] for r in recs)),
                "mean_markout_5": round(float(np.mean([r["mean_markout_5"] for r in recs])), 3),
                "mean_fill_rate": round(float(np.mean([r["fill_rate"] for r in recs])), 4),
                "mean_maker_ratio": round(float(np.mean([r["maker_fill_ratio"] for r in recs])), 4),
                "total_fees_paid_ticks": round(float(sum(r["fees_paid_ticks"] for r in recs)), 2),
                "total_volume": int(sum(r["volume"] for r in recs)),
                "mean_strategy_switches": round(float(np.mean([r["strategy_switches"] for r in recs])), 2),
                "p50_latency_us": round(float(np.percentile(all_lat_us, 50)), 2),
                "p95_latency_us": round(float(np.percentile(all_lat_us, 95)), 2),
                "p99_latency_us": round(float(np.percentile(all_lat_us, 99)), 2),
                "invariant_violations": int(sum(r["invariant_violations"] for r in recs)),
            }

        report["suites"][sname] = suite_out

    if sample_decision_mm is not None:
        sample_decision_mm.export_decision_log(decision_log_out)

    _atomic_write_text(out_json, json.dumps(report, indent=2))
    return report


def run_performance_profile(
    *,
    checkpoint_path: Path = Path("checkpoints/contextual_bandit.json"),
    out_json: Path = Path("reports/performance_profile.json"),
) -> dict[str, Any]:
    """Run cProfile hotspot breakdown and tracemalloc memory footprint check."""
    bandit = LinUCBStrategyBandit.load_checkpoint(checkpoint_path) if checkpoint_path.exists() else None
    schedule = default_regime_switch_schedule(steps_per_phase=300)

    def _workload() -> dict[str, Any]:
        mm = AgenticMarketMaker(AgentConfig(agent_id="agentic_mm"), review_interval=100, bandit=bandit, freeze_learning=True)
        strats = [
            mm,
            AdversarialMarketMaker(AgentConfig(agent_id="adversarial_mm")),
            AvellanedaStoikovBaseline(AgentConfig(agent_id="pure_as_mm")),
            NaiveSymmetricMarketMaker(agent_id="naive_mm"),
        ]
        return run_regime_switching_episode(strats, schedule=schedule, seed=EVAL_BASE_SEED + 901)

    tracemalloc.start()
    t0 = time.perf_counter()
    prof = cProfile.Profile()
    prof.enable()
    res = _workload()
    prof.disable()
    elapsed_s = time.perf_counter() - t0
    current_bytes, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    sio = io.StringIO()
    ps = pstats.Stats(prof, stream=sio).sort_stats("tottime")
    ps.print_stats(12)

    top_hotspots: list[dict[str, Any]] = []
    for func, stat in sorted(ps.stats.items(), key=lambda kv: kv[1][2], reverse=True)[:10]:
        filename, lineno, func_name = func
        cc, nc, tt, ct, _ = stat
        top_hotspots.append(
            {
                "function": f"{Path(filename).name}:{lineno}({func_name})",
                "calls": nc,
                "tottime_s": round(tt, 4),
                "cumtime_s": round(ct, 4),
            }
        )

    prof_report = {
        "steps_profiled": 1200,
        "elapsed_seconds": round(elapsed_s, 4),
        "steps_per_sec": round(1200 / max(1e-6, elapsed_s), 1),
        "memory_current_kb": round(current_bytes / 1024.0, 2),
        "memory_peak_mb": round(peak_bytes / (1024.0 * 1024.0), 3),
        "invariant_violations": sum(int(r["invariant_violations"]) for r in res.values()),
        "top_cpu_hotspots": top_hotspots,
        "raw_pstats_top12": sio.getvalue(),
    }
    _atomic_write_text(out_json, json.dumps(prof_report, indent=2))
    return prof_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Controlled 4-Way Benchmark & Performance Profiler")
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--base-seed", type=int, default=EVAL_BASE_SEED + 1000)
    args = parser.parse_args()

    bench = run_controlled_4way_benchmark(episodes=args.episodes, base_seed=args.base_seed)
    prof = run_performance_profile()

    print(f"=== Controlled 4-Way Benchmark (base_seed={bench['base_seed']}, episodes={bench['episodes_per_suite']}) ===")
    for sname, sdata in bench["suites"].items():
        print(f"\n[{sname}] ({sdata['wall_seconds']}s, {sdata['steps_per_sec']} steps/s)")
        for aid in ("agentic_mm", "hybrid_rule_mm", "adversarial_mm", "pure_as_mm", "naive_mm"):
            m = sdata["agents"][aid]
            print(
                f"  {aid:<16} Mean={m['mean_pnl_ticks']:+7.1f}±{m['ci95_pnl_ticks']:<5.1f} "
                f"Tot={m['total_pnl_ticks']:+8.1f} Shp={m['mean_step_sharpe']:5.2f} "
                f"DD={m['mean_max_drawdown_ticks']:6.1f} MaxQ={m['max_abs_inventory']:2d} "
                f"Mk5={m['mean_markout_5']:+5.2f} Fill={m['mean_fill_rate']*100:5.2f}% "
                f"Mkr={m['mean_maker_ratio']*100:5.1f}% Sw={m['mean_strategy_switches']:4.1f} "
                f"p99={m['p99_latency_us']:5.1f}us Viol={m['invariant_violations']}"
            )
    print(
        f"\n=== Performance Profile (1,200 steps, 4 strategies) ===\n"
        f"Elapsed={prof['elapsed_seconds']}s ({prof['steps_per_sec']} steps/s) | "
        f"PeakMemory={prof['memory_peak_mb']} MB | InvViol={prof['invariant_violations']}"
    )
    for hs in prof["top_cpu_hotspots"][:6]:
        print(f"  {hs['function']:<42} calls={hs['calls']:<7} tot={hs['tottime_s']}s cum={hs['cumtime_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
