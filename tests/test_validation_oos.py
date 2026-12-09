"""Stage 5 system-level validation, out-of-sample adversarial stress, and reproducibility tests."""

from __future__ import annotations

import math
from pathlib import Path

from amm.adversaries import PRESET_REGIMES, RegimeConfig, make_out_of_sample_regime
from amm.bandit import BanditConfig, LinUCBStrategyBandit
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
)
from amm.simulator import EVAL_BASE_SEED, run_regime_switching_episode, run_tournament_episode
from amm.strategy import AdversarialMarketMaker, AvellanedaStoikovBaseline, NaiveSymmetricMarketMaker
from amm.types import AgentConfig, L2Level, L2Snapshot


def test_five_agents_independent_contracts_and_invalid_inputs() -> None:
    """Verify each of the 5 supervisory agents independently handles normal and invalid inputs."""
    env = PolicyEnvelope()
    base = AgentConfig()
    tel = WindowTelemetry(1, 1, 50, 50, 0.35, 0.48, 2.0, 0.28, 3.4, 5.2, 2.0, -4, 8, -15.0, 45.0, 12, "adversarial_mm")

    # 1) MarketAnalystAgent
    analyst = MarketAnalystAgent()
    assess = analyst.analyze(tel)
    assert assess.regime == "toxic_informed" and 0.0 <= assess.confidence <= 1.0

    # 2) StrategySelectionAgent (invalid LLM response raises ValueError cleanly)
    class BadSelectorReasoner:
        def infer(self, role, telemetry, context):
            return {"strategy_name": "nonexistent_strategy"}

    import pytest
    with pytest.raises(ValueError):
        StrategySelectionAgent(BadSelectorReasoner()).select(tel, assess, "adversarial_mm", 2, env)

    # 3) AdaptiveParameterAgent clamps extreme inputs within PolicyEnvelope
    class ExtremeParamReasoner:
        def infer(self, role, telemetry, context):
            return {"gamma_base": 0.0001, "toxicity_spread_coeff": 999.0, "vpin_defensive_threshold": 0.99, "vpin_halt_threshold": 0.50, "base_order_qty": 100}

    prop = AdaptiveParameterAgent(ExtremeParamReasoner()).propose(tel, assess, base, base, env)
    assert env.gamma_range[0] <= prop.gamma_base <= env.gamma_range[1]
    assert env.tox_coeff_range[0] <= prop.toxicity_spread_coeff <= env.tox_coeff_range[1]
    assert prop.vpin_defensive_threshold < prop.vpin_halt_threshold

    # 4) RiskSupervisorAgent rejects attempted cap relaxation
    class RelaxRiskReasoner:
        def infer(self, role, telemetry, context):
            return {"approved": True, "force_halt": False, "max_inventory_cap": 999, "max_drawdown_cap": 9999.0}

    verdict = RiskSupervisorAgent(RelaxRiskReasoner()).review(tel, assess, prop, base, env)
    assert verdict.max_inventory_cap <= base.max_inventory
    assert verdict.max_drawdown_cap <= base.max_drawdown_ticks
    assert verdict.veto_reason == "attempted_risk_relaxation_rejected"

    # 5) PerformanceEvaluationAgent rolls back on severe adverse markout
    perf = PerformanceEvaluationAgent()
    ev = perf.evaluate(
        WindowTelemetry(3, 101, 150, 50, 0.4, 0.5, 1.5, 0.2, -2.0, 4.0, 2.0, 0, 4, -30.0, 40.0, 6, "defensive_wide_mm"),
        [10.0, -30.0],
        promotion_drawdown_baseline=20.0,
        is_adapted=True,
        envelope=env,
    )
    assert ev.rollback_triggered is True


def test_orchestrator_timeout_and_empty_l2_snapshot_resilience() -> None:
    """Verify timeout_ms=0 triggers safe fallback and empty snapshots never crash on_step."""
    mm_timeout = HybridAgenticMarketMaker(review_interval=20, supervisory_timeout_ms=0.0)
    empty_snap = L2Snapshot(1, (), (), None, 0.01, 1.0)
    for t in range(1, 25):
        q = mm_timeout.on_step(empty_snap, (), (), inventory=0, equity_ticks=0.0, drawdown_ticks=0.0, cancel_to_trade_ratio=float("nan"))
        assert q.bid_ticks is None and q.ask_ticks is None and q.bid_qty == 0 and q.ask_qty == 0

    diag = mm_timeout.supervisory_diagnostics()
    assert diag["fallback_count"] == 1
    assert diag["decision_log"][0].rejection_reason == "TimeoutError"

    # Partially populated one-sided L2 snapshot must still return safe uncrossed quote.
    one_sided = L2Snapshot(25, (L2Level(10_000, 5, 1),), (), 10_000, 0.01, 1.0)
    q_one = mm_timeout.on_step(one_sided, (), (), inventory=0, equity_ticks=0.0, drawdown_ticks=0.0, cancel_to_trade_ratio=1.0)
    assert q_one.ask_ticks is None or q_one.ask_ticks > 10_000


def test_untouched_oos_stress_scenarios_and_checkpoint_reproducibility() -> None:
    """Validate frozen trained checkpoint across all preset regimes, OOS stress, and replay determinism."""
    ckpt_path = Path(__file__).resolve().parents[1] / "checkpoints" / "contextual_bandit.json"
    if ckpt_path.exists():
        bandit = LinUCBStrategyBandit.load_checkpoint(ckpt_path)
    else:
        bandit = LinUCBStrategyBandit(BanditConfig(seed=42))

    steps_before = bandit.training_steps
    pulls_before = dict(bandit.pull_counts)

    # Test against unseen OOS randomized regime + sudden flash_crash + cascade + spoofing.
    oos_schedule = (
        make_out_of_sample_regime(seed=EVAL_BASE_SEED + 888, steps=150),
        PRESET_REGIMES["flash_crash"].__class__(name="sudden_flash", steps=150, base_vol_ticks=1.6, jump_prob=0.05, cascade_prob=0.14),
        PRESET_REGIMES["spoofing"].__class__(name="spoof_burst", steps=150, spoof_prob=0.5, spoof_qty=24),
    )

    def _run_once() -> dict[str, dict]:
        mm_bandit = HybridAgenticMarketMaker(
            AgentConfig(agent_id="agentic_bandit_mm"),
            review_interval=50,
            bandit=bandit,
            freeze_learning=True,
        )
        mm_rule = HybridAgenticMarketMaker(
            AgentConfig(agent_id="hybrid_agentic_mm"),
            review_interval=50,
            freeze_learning=True,
        )
        return run_regime_switching_episode(
            [
                mm_bandit,
                mm_rule,
                AdversarialMarketMaker(AgentConfig(agent_id="adversarial_mm")),
                AvellanedaStoikovBaseline(AgentConfig(agent_id="pure_as_mm")),
                NaiveSymmetricMarketMaker(agent_id="naive_mm"),
            ],
            schedule=oos_schedule,
            seed=EVAL_BASE_SEED + 777,
        )

    r1 = _run_once()
    r2 = _run_once()

    # Exact bit-for-bit reproducibility & zero invariant violations across all 5 participants.
    for aid in ("agentic_bandit_mm", "hybrid_agentic_mm", "adversarial_mm", "pure_as_mm", "naive_mm"):
        assert r1[aid]["invariant_violations"] == 0
        assert r1[aid]["pnl_ticks"] == r2[aid]["pnl_ticks"]
        assert r1[aid]["volume"] == r2[aid]["volume"]
        assert math.isfinite(r1[aid]["step_sharpe"])
        assert abs(r1[aid]["step_pnls_sum"] - r1[aid]["pnl_ticks"]) < 1e-6

    # Evaluation MUST NOT mutate checkpoint weights or pull counts.
    assert bandit.training_steps == steps_before
    assert bandit.pull_counts == pulls_before

    # Verify new additive execution quality & switch telemetry fields.
    for aid in ("agentic_bandit_mm", "hybrid_agentic_mm", "adversarial_mm", "pure_as_mm", "naive_mm"):
        rec = r1[aid]
        assert 0.0 <= rec["fill_rate"] <= 1.0
        assert 0.0 <= rec["maker_fill_ratio"] <= 1.0
        assert isinstance(rec["quoted_qty"], int) and rec["quoted_qty"] >= rec["volume"]
        assert isinstance(rec["fees_paid_ticks"], float) or isinstance(rec["fees_paid_ticks"], int)
        assert math.isfinite(rec["fees_paid_ticks"])
        assert isinstance(rec["strategy_switches"], int) and rec["strategy_switches"] >= 0


def test_dashboard_renders_agentic_observability_and_escapes_xss(tmp_path: Path) -> None:
    """Verify extended HTML dashboard renders training/4-way/decision log sections safely without raw XSS."""
    from amm.cli import _render_html_report

    out = tmp_path / "agentic_dashboard.html"
    agentic_payload = {
        "training_metrics": {
            "validation_passed": True,
            "convergence_history": [{"epoch": 1, "mean_train_pnl_ticks": 149.0, "total_training_updates": 152, "theta_delta_l2": 3.04, "pull_counts": {"adversarial_mm": 19}, "degenerate_detected": False}],
            "validation_metrics": {"val_seeds": [500, 501], "agentic_bandit_mm": {"mean_pnl_ticks": 100.6, "mean_step_sharpe": 1.1, "mean_max_drawdown_ticks": 87.3}},
        },
        "decision_log": {
            "diagnostics": {"active_strategy": "adversarial_mm", "strategy_switches": 1, "rollback_count": 0, "veto_count": 0, "conflicts_resolved": 1, "supervisory_avg_ms": 0.9},
            "decisions": [{
                "step": 50,
                "observed_vpin": 0.31,
                "observed_sigma_ticks": 1.2,
                "observed_window_pnl": 42.0,
                "observed_drawdown_ticks": 5.0,
                "analyst_regime": "toxic_informed",
                "analyst_confidence": 0.85,
                "proposed_strategy": "naive_mm",
                "applied_strategy": "adversarial_mm",
                "applied_params": {"gamma_base": 0.08, "toxicity_spread_coeff": 17.5, "base_order_qty": 3},
                "conflict_resolution": "<script>alert('xss_conflict')</script>",
                "accepted": True,
                "rollback_triggered": False,
            }],
        },
    }
    _render_html_report({}, [], out, agentic_data=agentic_payload)
    html_txt = out.read_text(encoding="utf-8")
    assert "Hybrid Agentic System &amp; Training Observability" in html_txt
    assert "LinUCB Contextual Bandit Training" in html_txt
    assert "Agent Decision Log" in html_txt
    assert "<script>alert('xss_conflict')</script>" not in html_txt
    assert "&lt;script&gt;alert(&#x27;xss_conflict&#x27;)&lt;/script&gt;" in html_txt
