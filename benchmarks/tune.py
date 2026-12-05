"""Grid search calibration strictly on TUNE_SEEDS (0..5), disjoint from EVAL_BASE_SEED (1000+)."""

from __future__ import annotations

import argparse
from dataclasses import replace
from itertools import product

from amm.adversaries import PRESET_REGIMES
from amm.simulator import EVAL_BASE_SEED, TUNE_SEEDS, run_tournament_episode
from amm.strategy import AdversarialMarketMaker
from amm.types import AgentConfig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Grid search on TUNE_SEEDS (0..5)")
    parser.add_argument("--steps", type=int, default=1200, help="Simulation steps per tuning episode")
    args = parser.parse_args(argv)
    if args.steps < 1:
        parser.error("--steps must be >= 1")

    assert all(s < EVAL_BASE_SEED for s in TUNE_SEEDS), "TUNE_SEEDS must be disjoint from eval seeds"
    regime = replace(PRESET_REGIMES["toxic_informed"], steps=args.steps)

    grid = list(
        product(
            (0.04, 0.06, 0.08),      # gamma_base
            (10.0, 14.0, 18.0),      # toxicity_spread_coeff
            (0.55, 0.58, 0.65),      # vpin_defensive_threshold
        )
    )

    scored: list[tuple[float, float, float, AgentConfig]] = []
    for gamma, tox_coeff, vpin_def in grid:
        cfg = AgentConfig(
            gamma_base=gamma,
            toxicity_spread_coeff=tox_coeff,
            vpin_defensive_threshold=vpin_def,
        )
        pnls = []
        sharpes = []
        for seed in TUNE_SEEDS:
            res = run_tournament_episode([AdversarialMarketMaker(cfg)], regime=regime, seed=seed)
            rec = res[cfg.agent_id]
            pnls.append(rec["pnl_ticks"])
            sharpes.append(rec["step_sharpe"])
        mean_sharpe = sum(sharpes) / len(sharpes)
        mean_pnl = sum(pnls) / len(pnls)
        scored.append((mean_sharpe, mean_pnl, gamma, cfg))

    scored.sort(key=lambda x: x[0], reverse=True)
    print("Top configurations on TUNE_SEEDS (0..5) [toxic_informed]:")
    for mean_sharpe, mean_pnl, _, cfg in scored[:5]:
        print(
            f"  StepSharpe={mean_sharpe:6.2f} | MeanPnL={mean_pnl:+7.1f} | "
            f"gamma={cfg.gamma_base} tox_coeff={cfg.toxicity_spread_coeff} vpin_def={cfg.vpin_defensive_threshold}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
