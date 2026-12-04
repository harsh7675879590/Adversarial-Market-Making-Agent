import hashlib
from dataclasses import replace

import pytest

from mm.risk import RiskLimits
from mm.sim import SCENARIOS, run_episode
from mm.strategy import FixedSpreadMM, make_defended, make_naive

ALL = {"fixed": FixedSpreadMM, "naive": make_naive, "defended": make_defended}


def digest(res):
    h = hashlib.sha256()
    for n, c in sorted(res.contestants.items()):
        h.update(repr((n, c.equity, c.inventory)).encode())
    return h.hexdigest()


def test_determinism_same_seed_bit_identical():
    cfg = replace(SCENARIOS["mixed"], steps=800)
    a, b = run_episode(ALL, cfg, seed=7), run_episode(ALL, cfg, seed=7)
    assert digest(a) == digest(b)
    assert digest(a) != digest(run_episode(ALL, cfg, seed=8))


@pytest.mark.parametrize("scenario", list(SCENARIOS))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_invariants_under_every_scenario(scenario, seed):
    """check=True asserts per-step: book never crossed/corrupt, |inventory| <= cap for every contestant."""
    cfg = replace(SCENARIOS[scenario], steps=1200)
    res = run_episode(ALL, cfg, seed=seed, check=True)
    assert res.zero_sum, "cash/inventory not conserved across all participants"


def test_inventory_cap_holds_under_toxic_stress_with_tight_cap():
    cfg = replace(SCENARIOS["toxic"], steps=1500)
    res = run_episode(ALL, cfg, seed=11, limits=RiskLimits(max_inv=5), check=True)
    assert all(max(abs(i) for i in c.inventory) <= 5 for c in res.contestants.values())


def test_accounting_reconciles_with_fills():
    cfg = replace(SCENARIOS["mixed"], steps=600)
    res = run_episode({"d": make_defended}, cfg, seed=3)
    c = res.contestants["d"]
    from mm.types import Side
    inv = sum(f.qty if f.taker_side is Side.SELL else -f.qty for f in c.fills)
    assert inv == c.inventory[-1]


def test_kill_switch_stops_losses():
    cfg = replace(SCENARIOS["toxic"], steps=1500)
    res = run_episode({"naive": make_naive}, cfg, seed=5, limits=RiskLimits(max_drawdown=1.0))
    assert res.contestants["naive"].halted


def test_buggy_strategy_cannot_breach_limits():
    """Adversarial strategy output (huge sizes, NaN, crossed, absurd prices) is neutralised by the guard."""
    from mm.types import Quotes

    class Evil:
        name = "evil"
        def __init__(self): self.i = 0
        def quote(self, obs):
            self.i += 1
            return [Quotes(float("nan"), 10**6, 10_000, 10**6), Quotes(10_005, 99, 9_990, 99),
                    Quotes(-5, 3, 10**9, 3), Quotes(10_000, 7, 10_001, 7)][self.i % 4]

    res = run_episode({"evil": Evil}, replace(SCENARIOS["toxic"], steps=1500), seed=2, check=True)
    assert max(abs(i) for i in res.contestants["evil"].inventory) <= 20
    assert res.zero_sum and res.contestants["evil"].corrected_quotes > 0
