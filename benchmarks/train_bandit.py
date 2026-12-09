"""Reproducible LinUCB Contextual Bandit training and holdout validation workflow.

Enforces strict disjoint seed separation:
  - TUNE_SEEDS = 0..5 (benchmarks/tune.py)
  - TRAIN_SEEDS = 100..107 (bandit online training updates)
  - VAL_SEEDS = 500..503 (frozen holdout validation, no updates)
  - EVAL_BASE_SEED = 1000+ (untouched final evaluation suite)
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
from typing import Any
import numpy as np

from amm.adversaries import PRESET_REGIMES, RegimeConfig, make_out_of_sample_regime
from amm.bandit import BanditConfig, LinUCBStrategyBandit
from amm.cli import _atomic_write_text
from amm.hybrid import HybridAgenticMarketMaker, default_regime_switch_schedule
from amm.simulator import EVAL_BASE_SEED, TUNE_SEEDS, run_regime_switching_episode
from amm.strategy import AdversarialMarketMaker
from amm.types import AgentConfig

TRAIN_SEEDS: tuple[int, ...] = (100, 101, 102, 103, 104, 105, 106, 107)
VAL_SEEDS: tuple[int, ...] = (500, 501, 502, 503)


def _theta_distance(prev: dict[str, list[float]], curr: dict[str, list[float]]) -> float:
    total_sq = 0.0
    for arm in prev:
        a = np.asarray(prev[arm], dtype=np.float64)
        b = np.asarray(curr[arm], dtype=np.float64)
        diff = b - a
        total_sq += float(diff @ diff)
    return math.sqrt(total_sq)


def _build_train_schedule(seed: int, steps_per_phase: int) -> tuple[RegimeConfig, ...]:
    if seed % 2 == 0:
        return default_regime_switch_schedule(steps_per_phase=steps_per_phase)
    return (
        make_out_of_sample_regime(seed=seed * 11 + 1, steps=steps_per_phase),
        replace(PRESET_REGIMES["flash_crash"], steps=steps_per_phase),
        make_out_of_sample_regime(seed=seed * 11 + 2, steps=steps_per_phase),
        replace(PRESET_REGIMES["spoofing"], steps=steps_per_phase),
    )


def _evaluate_frozen(
    bandit: LinUCBStrategyBandit,
    seeds: tuple[int, ...],
    steps_per_phase: int,
    review_interval: int,
) -> dict[str, Any]:
    val_schedule = default_regime_switch_schedule(steps_per_phase=steps_per_phase)
    pnl_bandit, sharpe_bandit, dd_bandit = [], [], []
    pnl_rule, sharpe_rule, dd_rule = [], [], []
    pnl_static, sharpe_static, dd_static = [], [], []
    violations = 0

    for seed in seeds:
        mm_bandit = HybridAgenticMarketMaker(
            AgentConfig(agent_id="agentic_bandit_mm"),
            review_interval=review_interval,
            bandit=bandit,
            freeze_learning=True,
        )
        mm_rule = HybridAgenticMarketMaker(
            AgentConfig(agent_id="hybrid_rule_mm"),
            review_interval=review_interval,
            freeze_learning=True,
        )
        mm_static = AdversarialMarketMaker(AgentConfig(agent_id="adversarial_mm"))

        res = run_regime_switching_episode(
            [mm_bandit, mm_rule, mm_static],
            schedule=val_schedule,
            seed=seed,
        )
        violations += sum(int(res[k]["invariant_violations"]) for k in res)
        pnl_bandit.append(float(res["agentic_bandit_mm"]["pnl_ticks"]))
        sharpe_bandit.append(float(res["agentic_bandit_mm"]["step_sharpe"]))
        dd_bandit.append(float(res["agentic_bandit_mm"]["max_drawdown_ticks"]))

        pnl_rule.append(float(res["hybrid_rule_mm"]["pnl_ticks"]))
        sharpe_rule.append(float(res["hybrid_rule_mm"]["step_sharpe"]))
        dd_rule.append(float(res["hybrid_rule_mm"]["max_drawdown_ticks"]))

        pnl_static.append(float(res["adversarial_mm"]["pnl_ticks"]))
        sharpe_static.append(float(res["adversarial_mm"]["step_sharpe"]))
        dd_static.append(float(res["adversarial_mm"]["max_drawdown_ticks"]))

    n = float(len(seeds))
    return {
        "val_seeds": list(seeds),
        "invariant_violations": violations,
        "agentic_bandit_mm": {
            "mean_pnl_ticks": round(sum(pnl_bandit) / n, 2),
            "mean_step_sharpe": round(sum(sharpe_bandit) / n, 3),
            "mean_max_drawdown_ticks": round(sum(dd_bandit) / n, 2),
        },
        "hybrid_rule_mm": {
            "mean_pnl_ticks": round(sum(pnl_rule) / n, 2),
            "mean_step_sharpe": round(sum(sharpe_rule) / n, 3),
            "mean_max_drawdown_ticks": round(sum(dd_rule) / n, 2),
        },
        "adversarial_mm": {
            "mean_pnl_ticks": round(sum(pnl_static) / n, 2),
            "mean_step_sharpe": round(sum(sharpe_static) / n, 3),
            "mean_max_drawdown_ticks": round(sum(dd_static) / n, 2),
        },
    }


def train_and_validate(
    *,
    epochs: int = 3,
    steps_per_phase: int = 250,
    review_interval: int = 50,
    alpha: float = 0.65,
    seed: int = 42,
    checkpoint_dir: Path = Path("checkpoints"),
) -> dict[str, Any]:
    if not set(TRAIN_SEEDS).isdisjoint(VAL_SEEDS):
        raise ValueError("TRAIN_SEEDS and VAL_SEEDS must be disjoint")
    if not set(TRAIN_SEEDS).isdisjoint(TUNE_SEEDS) or not set(VAL_SEEDS).isdisjoint(TUNE_SEEDS):
        raise ValueError("Train/Val seeds must be disjoint from TUNE_SEEDS")
    if max(TRAIN_SEEDS + VAL_SEEDS) >= EVAL_BASE_SEED:
        raise ValueError("Train/Val seeds must remain strictly below EVAL_BASE_SEED")

    bandit = LinUCBStrategyBandit(BanditConfig(alpha=alpha, seed=seed))
    convergence_history: list[dict[str, Any]] = []
    prev_theta = bandit.theta_snapshot()

    for epoch in range(1, epochs + 1):
        epoch_pnls: list[float] = []
        epoch_violations = 0
        for tr_seed in TRAIN_SEEDS:
            schedule = _build_train_schedule(tr_seed + (epoch - 1) * 10, steps_per_phase)
            mm_train = HybridAgenticMarketMaker(
                AgentConfig(agent_id="agentic_bandit_mm"),
                review_interval=review_interval,
                bandit=bandit,
                freeze_learning=False,
            )
            res = run_regime_switching_episode([mm_train], schedule=schedule, seed=tr_seed + (epoch - 1) * 10)
            rec = res["agentic_bandit_mm"]
            epoch_pnls.append(float(rec["pnl_ticks"]))
            epoch_violations += int(rec["invariant_violations"])

        curr_theta = bandit.theta_snapshot()
        theta_delta = _theta_distance(prev_theta, curr_theta)
        prev_theta = curr_theta
        is_deg, deg_reason = bandit.detect_degenerate_policy()

        convergence_history.append(
            {
                "epoch": epoch,
                "mean_train_pnl_ticks": round(sum(epoch_pnls) / len(epoch_pnls), 2),
                "total_training_updates": bandit.training_steps,
                "theta_delta_l2": round(theta_delta, 4),
                "pull_counts": dict(bandit.pull_counts),
                "mean_rewards_by_arm": {
                    a: round(bandit.reward_sums[a] / max(1, bandit.pull_counts[a]), 4)
                    for a in bandit.config.arms
                },
                "train_invariant_violations": epoch_violations,
                "degenerate_detected": is_deg,
                "degenerate_reason": deg_reason,
            }
        )

    val_metrics = _evaluate_frozen(bandit, VAL_SEEDS, steps_per_phase, review_interval)
    is_deg, deg_reason = bandit.detect_degenerate_policy()
    validation_passed = (not is_deg) and val_metrics["invariant_violations"] == 0

    report = {
        "training_config": {
            "epochs": epochs,
            "steps_per_phase": steps_per_phase,
            "review_interval": review_interval,
            "alpha": alpha,
            "seed": seed,
            "train_seeds": list(TRAIN_SEEDS),
            "val_seeds": list(VAL_SEEDS),
            "eval_base_seed_untouched": EVAL_BASE_SEED,
        },
        "convergence_history": convergence_history,
        "validation_metrics": val_metrics,
        "degenerate_detected": is_deg,
        "degenerate_reason": deg_reason,
        "validation_passed": validation_passed,
    }

    ckpt_path = checkpoint_dir / "contextual_bandit.json"
    metrics_path = checkpoint_dir / "training_metrics.json"
    if validation_passed:
        bandit.save_checkpoint(ckpt_path, extra_metadata=report)
    _atomic_write_text(metrics_path, json.dumps(report, indent=2))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train LinUCB contextual bandit on disjoint TRAIN_SEEDS")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--steps-per-phase", type=int, default=250)
    parser.add_argument("--review-interval", type=int, default=50)
    parser.add_argument("--alpha", type=float, default=0.65)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    args = parser.parse_args(argv)

    rep = train_and_validate(
        epochs=args.epochs,
        steps_per_phase=args.steps_per_phase,
        review_interval=args.review_interval,
        alpha=args.alpha,
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
    )
    print("=== Contextual Bandit Training & Holdout Validation Summary ===")
    for row in rep["convergence_history"]:
        print(
            f"Epoch {row['epoch']}: MeanTrainPnL={row['mean_train_pnl_ticks']:+7.1f} | "
            f"Updates={row['total_training_updates']} | dTheta={row['theta_delta_l2']:.4f} | "
            f"Pulls={row['pull_counts']}"
        )
    vm = rep["validation_metrics"]
    print(f"Holdout Validation (VAL_SEEDS={vm['val_seeds']}, InvViol={vm['invariant_violations']}):")
    for k in ("agentic_bandit_mm", "hybrid_rule_mm", "adversarial_mm"):
        m = vm[k]
        print(f"  {k:<20} MeanPnL={m['mean_pnl_ticks']:+7.1f} | StepSharpe={m['mean_step_sharpe']:5.2f} | MaxDD={m['mean_max_drawdown_ticks']:5.1f}")
    print(f"Validation Passed: {rep['validation_passed']} | Saved to {args.checkpoint_dir}")
    return 0 if rep["validation_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
