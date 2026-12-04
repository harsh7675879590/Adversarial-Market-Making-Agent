"""Benchmark harness: solo (isolated) comparison per scenario, plus a head-to-head tournament.

Parameters were tuned ONLY on TUNE_SEEDS; every reported number uses disjoint EVAL_SEEDS.
Usage: python -m mm.cli bench [--seeds N] [--steps N] [--out results/]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace

from .metrics import mean_ci95, summarize
from .sim import SCENARIOS, run_episode
from .strategy import FixedSpreadMM, make_defended, make_naive

TUNE_SEEDS = list(range(0, 10))
EVAL_SEEDS = list(range(1000, 1000 + 1000))  # sliced by --seeds

STRATS = {
    "fixed_spread": FixedSpreadMM,
    "avellaneda_naive": make_naive,
    "avellaneda_defended": make_defended,
}
KEYS = ["pnl", "sharpe", "max_drawdown", "max_abs_inv", "mean_markout", "frac_toxic_lots", "p50_us", "p99_us"]


def solo(scenarios, seeds, steps):
    out = {}
    for sc, cfg in scenarios.items():
        cfg = replace(cfg, steps=steps)
        rows = {n: [] for n in STRATS}
        for s in seeds:
            for n, f in STRATS.items():
                r = run_episode({n: f}, cfg, seed=s, check=False)
                assert r.zero_sum
                rows[n].append(summarize(r.contestants[n], r.mids))
        out[sc] = {n: {k: mean_ci95([row[k] for row in rs]) for k in KEYS} for n, rs in rows.items()}
        out[sc]["_halted_runs"] = {n: sum(1 for row in rs if row["halted"]) for n, rs in rows.items()}
    return out


def tournament(seeds, steps):
    cfg = replace(SCENARIOS["mixed"], steps=steps)
    pnl = {n: [] for n in STRATS}
    wins = {n: 0 for n in STRATS}
    for s in seeds:
        r = run_episode(STRATS, cfg, seed=s)
        assert r.zero_sum
        p = {n: c.equity[-1] - c.equity[0] for n, c in r.contestants.items()}
        for n, v in p.items():
            pnl[n].append(v)
        wins[max(p, key=p.get)] += 1
    return {n: {"pnl": mean_ci95(v), "wins": wins[n]} for n, v in pnl.items()}


def fmt(ci):
    return f"{ci[0]:,.1f} ± {ci[1]:,.1f}"


def to_markdown(res, tour, meta):
    L = [f"Environment: {meta}", ""]
    for sc, d in res.items():
        L += [f"### Scenario: {sc}", "",
              "| strategy | PnL (ticks·lots) | Sharpe | max DD | max abs inv | mean markout | toxic-lot frac | p50 µs | p99 µs |",
              "|---|---|---|---|---|---|---|---|---|"]
        for n in STRATS:
            m = d[n]
            L.append(f"| {n} | {fmt(m['pnl'])} | {m['sharpe'][0]:.2f} | {m['max_drawdown'][0]:.1f} | "
                     f"{m['max_abs_inv'][0]:.1f} | {m['mean_markout'][0]:.2f} | {m['frac_toxic_lots'][0]:.2f} | "
                     f"{m['p50_us'][0]:.1f} | {m['p99_us'][0]:.1f} |")
        L.append("")
    L += ["### Head-to-head tournament (all three strategies in one market, scenario=mixed)", "",
          "| strategy | mean PnL ± 95% CI | wins |", "|---|---|---|"]
    for n, t in tour.items():
        L.append(f"| {n} | {fmt(t['pnl'])} | {t['wins']} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    seeds = EVAL_SEEDS[: a.seeds]
    assert not set(seeds) & set(TUNE_SEEDS)
    t0 = time.time()
    res = solo(SCENARIOS, seeds, a.steps)
    tour = tournament(seeds, a.steps)
    import platform
    meta = f"python {platform.python_version()}, {platform.machine()}, {a.seeds} eval seeds (1000+), {a.steps} steps/run, wall {time.time()-t0:.1f}s"
    os.makedirs(a.out, exist_ok=True)
    md = to_markdown(res, tour, meta)
    open(os.path.join(a.out, "benchmark.md"), "w").write(md)
    json.dump({"solo": res, "tournament": tour, "meta": meta}, open(os.path.join(a.out, "benchmark.json"), "w"), indent=1)
    print(md)

