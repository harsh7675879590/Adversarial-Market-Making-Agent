"""Untouched Out-of-Sample evaluation script on EVAL_BASE_SEED (1000+) suites."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from typing import Any

from amm.adversaries import PRESET_REGIMES, RegimeConfig, make_out_of_sample_regime
from amm.bandit import LinUCBStrategyBandit
from amm.cli import _atomic_write_text
from amm.hybrid import HybridAgenticMarketMaker, default_regime_switch_schedule
from amm.simulator import EVAL_BASE_SEED, run_regime_switching_episode, run_tournament_episode
from amm.strategy import AdversarialMarketMaker, AvellanedaStoikovBaseline, NaiveSymmetricMarketMaker
from amm.types import AgentConfig


def run_untouched_oos_evaluation(
    *,
    checkpoint_path: Path = Path("checkpoints/contextual_bandit.json"),
    episodes: int = 4,
    base_seed: int = EVAL_BASE_SEED + 500,
    out_path: Path = Path("reports/oos_evaluation.json"),
) -> dict[str, Any]:
    if base_seed < EVAL_BASE_SEED:
        raise ValueError(f"Evaluation seed must be >= EVAL_BASE_SEED ({EVAL_BASE_SEED})")
    bandit = LinUCBStrategyBandit.load_checkpoint(checkpoint_path) if checkpoint_path.exists() else None

    suites: dict[str, tuple[RegimeConfig, ...]] = {
        "benign": (PRESET_REGIMES["benign"],),
        "toxic_informed": (PRESET_REGIMES["toxic_informed"],),
        "flash_crash": (PRESET_REGIMES["flash_crash"],),
        "spoofing": (PRESET_REGIMES["spoofing"],),
        "dynamic_4phase_switch": default_regime_switch_schedule(steps_per_phase=300),
        "oos_randomized_stress": (
            make_out_of_sample_regime(seed=base_seed + 10, steps=400),
            make_out_of_sample_regime(seed=base_seed + 11, steps=400),
            make_out_of_sample_regime(seed=base_seed + 12, steps=400),
        ),
    }

    report: dict[str, Any] = {
        "base_seed": base_seed,
        "episodes_per_suite": episodes,
        "checkpoint_loaded": bandit is not None,
        "checkpoint_training_steps": bandit.training_steps if bandit is not None else 0,
        "suites": {},
    }

    for suite_name, schedule in suites.items():
        agg: dict[str, dict[str, list[float]]] = {}
        total_viols = 0
        for ep in range(episodes):
            seed = base_seed + ep * 41 + sum(ord(c) for c in suite_name)
            mm_bandit = HybridAgenticMarketMaker(
                AgentConfig(agent_id="agentic_bandit_mm"),
                review_interval=100,
                bandit=bandit,
                freeze_learning=True,
            )
            mm_rule = HybridAgenticMarketMaker(
                AgentConfig(agent_id="hybrid_rule_mm"),
                review_interval=100,
                freeze_learning=True,
            )
            strats = [
                mm_bandit,
                mm_rule,
                AdversarialMarketMaker(AgentConfig(agent_id="adversarial_mm")),
                AvellanedaStoikovBaseline(AgentConfig(agent_id="pure_as_mm")),
                NaiveSymmetricMarketMaker(agent_id="naive_mm"),
            ]
            res = run_regime_switching_episode(strats, schedule=schedule, seed=seed)
            for aid, rec in res.items():
                total_viols += int(rec["invariant_violations"])
                b = agg.setdefault(aid, {"pnl": [], "sharpe": [], "dd": [], "mk": [], "q": []})
                b["pnl"].append(float(rec["pnl_ticks"]))
                b["sharpe"].append(float(rec["step_sharpe"]))
                b["dd"].append(float(rec["max_drawdown_ticks"]))
                b["mk"].append(float(rec["mean_markout_5"]))
                b["q"].append(float(rec["max_abs_inventory"]))

        suite_summary: dict[str, Any] = {"invariant_violations": total_viols, "agents": {}}
        for aid, b in agg.items():
            n = float(len(b["pnl"]))
            suite_summary["agents"][aid] = {
                "mean_pnl_ticks": round(sum(b["pnl"]) / n, 2),
                "mean_step_sharpe": round(sum(b["sharpe"]) / n, 3),
                "mean_max_drawdown_ticks": round(sum(b["dd"]) / n, 2),
                "mean_markout_5": round(sum(b["mk"]) / n, 3),
                "max_abs_inventory": int(max(b["q"])),
            }
        report["suites"][suite_name] = suite_summary

    _atomic_write_text(out_path, json.dumps(report, indent=2))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run untouched OOS validation on EVAL_BASE_SEED+")
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--base-seed", type=int, default=EVAL_BASE_SEED + 500)
    args = parser.parse_args()

    rep = run_untouched_oos_evaluation(episodes=args.episodes, base_seed=args.base_seed)
    print(f"=== Untouched OOS Evaluation (base_seed={rep['base_seed']}, checkpoint_steps={rep['checkpoint_training_steps']}) ===")
    for sname, sdata in rep["suites"].items():
        print(f"\n[{sname}] (violations={sdata['invariant_violations']})")
        for aid, m in sdata["agents"].items():
            print(
                f"  {aid:<20} MeanPnL={m['mean_pnl_ticks']:+8.1f} | StepSharpe={m['mean_step_sharpe']:6.2f} | "
                f"MaxDD={m['mean_max_drawdown_ticks']:6.1f} | Markout5={m['mean_markout_5']:+6.2f} | Max|Q|={m['max_abs_inventory']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
