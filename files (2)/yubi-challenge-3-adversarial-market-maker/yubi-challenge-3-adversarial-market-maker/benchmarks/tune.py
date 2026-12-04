"""Grid search over defence parameters. Uses ONLY TUNE_SEEDS (disjoint from evaluation seeds)."""
from __future__ import annotations

import itertools
import os
import statistics
import sys
from dataclasses import replace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from mm.metrics import summarize  # noqa: E402
from mm.sim import SCENARIOS, run_episode  # noqa: E402
from mm.strategy import AvellanedaMM, MMConfig  # noqa: E402

TUNE_SEEDS = list(range(0, 6))
SCEN = ["mixed", "toxic", "volatile"]


def score(cfg: MMConfig, steps=2000) -> tuple[float, float]:
    pnls, dds = [], []
    for sc in SCEN:
        mc = replace(SCENARIOS[sc], steps=steps)
        for s in TUNE_SEEDS:
            r = run_episode({"x": lambda: AvellanedaMM(cfg)}, mc, seed=s)
            m = summarize(r.contestants["x"], r.mids)
            pnls.append(m["pnl"]); dds.append(m["max_drawdown"])
    return statistics.fmean(pnls), statistics.fmean(dds)


if __name__ == "__main__":
    base = MMConfig()
    naive = score(replace(base, defense=False))
    print("naive", naive)
    rows = []
    for beta, scale, pull, hor in itertools.product([0.5, 1.0, 2.0], [0.5, 1.0], [1.5, 2.5, 4.0], [2, 3, 5]):
        c = replace(base, tox_beta=beta, tox_scale=scale, pull_threshold=pull, markout_horizon=hor)
        rows.append((score(c), (beta, scale, pull, hor)))
    rows.sort(key=lambda r: -r[0][0])
    for (p, d), k in rows[:8]:
        print(f"pnl={p:8.1f} dd={d:6.1f} beta,scale,pull,horizon={k}")
