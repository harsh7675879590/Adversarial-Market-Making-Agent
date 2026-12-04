"""Performance metrics. Money is in tick*lot units; Sharpe is per-run (mean/std of per-step PnL * sqrt(N))."""
from __future__ import annotations

import math
import statistics

from .sim import ContestantResult
from .types import Side


def max_drawdown(equity: list[float]) -> float:
    peak, mdd = equity[0], 0.0
    for e in equity:
        peak = max(peak, e)
        mdd = max(mdd, peak - e)
    return mdd


def sharpe(equity: list[float]) -> float:
    diffs = [b - a for a, b in zip(equity, equity[1:])]
    if len(diffs) < 2:
        return 0.0
    sd = statistics.pstdev(diffs)
    return 0.0 if sd == 0 else statistics.fmean(diffs) / sd * math.sqrt(len(diffs))


def markouts(r: ContestantResult, mids: list[float], horizon: int = 5) -> list[float]:
    """Per-lot markout of every own fill: signed price move over `horizon` steps. Negative = picked off."""
    out: list[float] = []
    for f in r.fills:
        t = f.ts + horizon
        if t >= len(mids):
            continue
        we_bought = f.taker_side is Side.SELL
        sign = 1 if we_bought else -1
        out.extend([sign * (mids[t] - f.price)] * f.qty)
    return out


def summarize(r: ContestantResult, mids: list[float]) -> dict:
    mo = markouts(r, mids)
    dns = sorted(r.decision_ns)
    return {
        "pnl": r.equity[-1] - r.equity[0],
        "sharpe": sharpe(r.equity),
        "max_drawdown": max_drawdown(r.equity),
        "max_abs_inv": max(abs(i) for i in r.inventory),
        "mean_abs_inv": statistics.fmean(abs(i) for i in r.inventory),
        "n_fills": len(r.fills),
        "lots": sum(f.qty for f in r.fills),
        "mean_markout": statistics.fmean(mo) if mo else 0.0,
        "frac_toxic_lots": (sum(1 for m in mo if m < 0) / len(mo)) if mo else 0.0,
        "p50_us": dns[len(dns) // 2] / 1e3,
        "p99_us": dns[int(len(dns) * 0.99)] / 1e3,
        "halted": r.halted,
    }


def mean_ci95(xs: list[float]) -> tuple[float, float]:
    m = statistics.fmean(xs)
    if len(xs) < 2:
        return m, 0.0
    return m, 1.96 * statistics.stdev(xs) / math.sqrt(len(xs))
