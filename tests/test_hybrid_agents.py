"""Unit, chaos, deterministic replay, async worker, and regime-switching tests for HybridAgenticMarketMaker."""

from __future__ import annotations

import math
from typing import Any

from amm.adversaries import PRESET_REGIMES
from amm.hybrid import (
    AdaptiveParameterAgent,
    HybridAgenticMarketMaker,
    MarketAnalystAgent,
    PerformanceEvaluationAgent,
    PolicyEnvelope,
    RiskSupervisorAgent,
    StrategySelectionAgent,
    WindowTelemetry,
    default_regime_switch_schedule,
    run_hybrid_regime_switch_benchmark,
)
from amm.simulator import run_regime_switching_episode, run_tournament_episode
from amm.strategy import AdversarialMarketMaker, NaiveSymmetricMarketMaker
from amm.types import AgentConfig


class _ChaosReasoner:
    """Simulates a misbehaving / hallucinating / malicious LLM backend."""

    def __init__(self, mode: str) -> None:
        self.mode = mode

    def infer(self, role: str, telemetry: WindowTelemetry, context: dict[str, Any]) -> dict[str, Any]:
        if self.mode == "raise":
            raise TimeoutError("LLM gateway timeout")
        if self.mode == "nan_and_bounds":
            if role == "market_analyst":
                return {"regime": "benign", "confidence": 0.9, "toxicity_score": 0.2}
            if role == "strategy_selector":
                return {"strategy_name": "adversarial_mm"}
            if role == "adaptive_parameter":
                return {
                    "gamma_base": 99.0,  # out of bounds -> must clamp
                    "toxicity_spread_coeff": 100.0,
                    "vpin_defensive_threshold": 0.10,
                    "vpin_halt_threshold": 0.99,
                    "base_order_qty": 999,
                }
            if role == "risk_supervisor":
                return {"approved": True, "force_halt": False, "max_inventory_cap": 1000, "max_drawdown_cap": 9999.0}
        if self.mode == "garbage":
            return {"unexpected": "schema"}  # missing required fields -> fail closed
        return {}


def test_hybrid_regime_switching_deterministic_and_tape_replay() -> None:
    schedule = default_regime_switch_schedule(steps_per_phase=150)

    mm1 = HybridAgenticMarketMaker(review_interval=50)
    r1 = run_regime_switching_episode([mm1, NaiveSymmetricMarketMaker()], schedule=schedule, seed=3100)
    diag1 = mm1.supervisory_diagnostics()

    assert r1["hybrid_agentic_mm"]["invariant_violations"] == 0
    assert r1["hybrid_agentic_mm"]["step_count"] == 600
    assert abs(r1["hybrid_agentic_mm"]["step_pnls_sum"] - r1["hybrid_agentic_mm"]["pnl_ticks"]) < 1e-6
    assert diag1["policy_tape_len"] == 12  # 600 / 50 windows

    # Replaying recorded PolicyTape must reproduce bit-for-bit identical PnL & volume.
    tape = diag1["policy_tape"]
    mm_replay = HybridAgenticMarketMaker(review_interval=50, replay_tape=tape)
    r_rep = run_regime_switching_episode([mm_replay, NaiveSymmetricMarketMaker()], schedule=schedule, seed=3100)
    assert r_rep["hybrid_agentic_mm"]["pnl_ticks"] == r1["hybrid_agentic_mm"]["pnl_ticks"]
    assert r_rep["hybrid_agentic_mm"]["volume"] == r1["hybrid_agentic_mm"]["volume"]


def test_hybrid_llm_chaos_clamping_tighten_only_and_fallback() -> None:
    base = AgentConfig(agent_id="hybrid_agentic_mm", max_inventory=40, max_drawdown_ticks=350.0)
    env = PolicyEnvelope()

    # 1) Out-of-bounds parameter recommendation + attempted risk relaxation must be clamped / vetoed.
    chaos_bounds = _ChaosReasoner("nan_and_bounds")
    mm_clamped = HybridAgenticMarketMaker(
        base_config=base,
        envelope=env,
        review_interval=25,
        analyst=MarketAnalystAgent(chaos_bounds),
        selector=StrategySelectionAgent(chaos_bounds),
        param_agent=AdaptiveParameterAgent(chaos_bounds),
        risk_supervisor=RiskSupervisorAgent(chaos_bounds),
    )
    res_clamped = run_tournament_episode([mm_clamped], regime=PRESET_REGIMES["benign"], seed=3200)
    assert res_clamped["hybrid_agentic_mm"]["invariant_violations"] == 0
    diag = mm_clamped.supervisory_diagnostics()
    assert env.gamma_range[0] <= diag["active_gamma_base"] <= env.gamma_range[1]
    assert env.tox_coeff_range[0] <= diag["active_toxicity_coeff"] <= env.tox_coeff_range[1]
    assert env.vpin_def_range[0] <= diag["active_vpin_def"] <= env.vpin_def_range[1]
    assert all(
        e.max_inventory <= base.max_inventory and e.max_drawdown_ticks <= base.max_drawdown_ticks
        for e in diag["policy_tape"]
    )

    # 2) Timeout / malformed schema cleanly triggers fallback without interrupting quoting or violating invariants.
    for mode in ("raise", "garbage"):
        bad = _ChaosReasoner(mode)
        mm_fb = HybridAgenticMarketMaker(
            base_config=base,
            review_interval=30,
            analyst=MarketAnalystAgent(bad),
        )
        res_fb = run_tournament_episode(
            [mm_fb],
            regime=PRESET_REGIMES["toxic_informed"].__class__(name="short_tox", steps=90),
            seed=3201,
        )
        assert res_fb["hybrid_agentic_mm"]["invariant_violations"] == 0
        assert mm_fb.supervisory_diagnostics()["fallback_count"] == 3


def test_hybrid_shadow_gate_and_auto_rollback_and_hysteresis() -> None:
    env = PolicyEnvelope(strategy_cooldown_windows=2, min_switch_confidence=0.70, rollback_drawdown_delta_ticks=50.0)
    selector = StrategySelectionAgent()
    tel = WindowTelemetry(1, 1, 50, 50, 0.2, 0.25, 0.6, 0.1, 0.0, 1.0, 2.0, 0, 2, 10.0, 0.0, 5, "adversarial_mm")

    # Cooldown not met (windows_since_switch=1 < 2) -> hysteresis must hold current strategy.
    from amm.hybrid import RegimeAssessment
    hold = selector.select(tel, RegimeAssessment("flash_crash", 0.95, 0.9, "stress"), "adversarial_mm", 1, env)
    assert hold.strategy_name == "adversarial_mm" and hold.rationale == "hysteresis_hold"

    # Low confidence -> hysteresis holds even after cooldown elapsed.
    low_conf = selector.select(tel, RegimeAssessment("flash_crash", 0.50, 0.9, "uncertain"), "adversarial_mm", 3, env)
    assert low_conf.strategy_name == "adversarial_mm"

    # PerformanceEvaluationAgent triggers auto-rollback when drawdown delta breaches budget.
    perf = PerformanceEvaluationAgent()
    ev = perf.evaluate(
        telemetry=WindowTelemetry(2, 51, 100, 50, 0.6, 0.7, 1.5, 0.3, 0.2, 2.0, 2.0, 3, 5, -60.0, 80.0, 10, "defensive_wide_mm"),
        pnl_history=[10.0, -60.0],
        promotion_drawdown_baseline=10.0,
        is_adapted=True,
        envelope=env,
    )
    assert ev.rollback_triggered is True

    # Shadow gate rejecting candidate falls back safely to baseline config.
    mm_shadow = HybridAgenticMarketMaker(
        review_interval=25,
        shadow_validate=True,
        shadow_validator=lambda _cfg: False,
    )
    res_s = run_tournament_episode(
        [mm_shadow],
        regime=PRESET_REGIMES["benign"].__class__(name="short_shadow", steps=60),
        seed=3202,
    )
    assert res_s["hybrid_agentic_mm"]["invariant_violations"] == 0
    assert mm_shadow.supervisory_diagnostics()["fallback_count"] >= 1


def test_hybrid_async_worker_nonblocking_and_benchmark_runner() -> None:
    mm_async = HybridAgenticMarketMaker(review_interval=25, async_supervision=True)
    try:
        res = run_tournament_episode(
            [mm_async, AdversarialMarketMaker()],
            regime=PRESET_REGIMES["benign"].__class__(name="async_test", steps=120),
            seed=3300,
        )
        assert res["hybrid_agentic_mm"]["invariant_violations"] == 0
        assert all(math.isfinite(x) for x in [res["hybrid_agentic_mm"]["pnl_ticks"], res["hybrid_agentic_mm"]["step_sharpe"]])
    finally:
        mm_async.close()

    # Verify full dynamic regime-switch benchmark runs cleanly with zero violations.
    summary = run_hybrid_regime_switch_benchmark(episodes=1, base_seed=2100)
    assert set(summary.keys()) == {"hybrid_agentic_mm", "adversarial_mm", "pure_as_mm", "naive_mm"}
    assert all(m["total_invariant_violations"] == 0.0 for m in summary.values())
