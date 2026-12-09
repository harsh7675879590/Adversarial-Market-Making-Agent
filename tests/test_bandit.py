"""Unit, safety, checkpointing, rollback, and reproducibility tests for LinUCBStrategyBandit."""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pytest

from amm.bandit import (
    BanditConfig,
    LinUCBStrategyBandit,
    compute_risk_adjusted_reward,
    extract_context_features,
)
from amm.hybrid import HybridAgenticMarketMaker, WindowTelemetry, default_regime_switch_schedule
from amm.simulator import run_regime_switching_episode
from amm.types import AgentConfig


def _tel(idx: int, vpin: float, sigma: float, pnl: float, dd: float, inv: int = 2) -> WindowTelemetry:
    return WindowTelemetry(
        window_index=idx,
        start_step=(idx - 1) * 50 + 1,
        end_step=idx * 50,
        steps_observed=50,
        mean_vpin=vpin,
        max_vpin=min(1.0, vpin + 0.1),
        mean_sigma_ticks=sigma,
        mean_abs_ofi=0.2,
        mean_adverse_markout=1.5,
        mean_c2t=4.5,
        mean_spread_ticks=2.0,
        end_inventory=inv,
        max_abs_inventory=max(abs(inv), 4),
        window_pnl_ticks=pnl,
        drawdown_ticks=dd,
        fills_count=8,
        active_strategy="adversarial_mm",
    )


def test_bandit_config_bounds_and_nonfinite_rejection() -> None:
    with pytest.raises(ValueError):
        BanditConfig(arms=())
    with pytest.raises(ValueError):
        BanditConfig(arms=("adversarial_mm", "adversarial_mm"))
    with pytest.raises(ValueError):
        BanditConfig(alpha=float("nan"))
    with pytest.raises(ValueError):
        BanditConfig(l2_reg=0.0)

    b = LinUCBStrategyBandit(BanditConfig(seed=7))
    tel = _tel(1, 0.25, 1.2, 20.0, 5.0)
    assert b.update(tel, "unknown_arm", 1.0) is False
    assert b.update(tel, "adversarial_mm", float("nan")) is False
    assert b.update(tel, "adversarial_mm", float("inf")) is False
    assert b.training_steps == 0

    bad_tel = _tel(1, float("nan"), 1.2, 10.0, 5.0)
    assert b.update(bad_tel, "adversarial_mm", 1.0) is False
    dec = b.select_arm(bad_tel, explore=True)
    assert dec.arm == "adversarial_mm" and math.isfinite(dec.ucb_score)


def test_bandit_learning_determinism_and_degenerate_detection() -> None:
    b1 = LinUCBStrategyBandit(BanditConfig(seed=11))
    b2 = LinUCBStrategyBandit(BanditConfig(seed=11))
    calm = _tel(1, 0.20, 0.9, 15.0, 2.0)
    crash = _tel(2, 0.65, 2.8, -10.0, 90.0)

    for _ in range(5):
        a1 = b1.select_arm(calm, explore=True).arm
        a2 = b2.select_arm(calm, explore=True).arm
        assert a1 == a2
        b1.update(calm, a1, 1.0 if a1 == "adversarial_mm" else -0.2)
        b2.update(calm, a2, 1.0 if a2 == "adversarial_mm" else -0.2)

    assert b1.theta_snapshot() == b2.theta_snapshot()

    # Check feature vector is bounded and finite.
    feat = extract_context_features(crash)
    assert feat.shape == (8,) and np.all(np.isfinite(feat))

    # Check degenerate collapse onto naive_mm is flagged.
    b_deg = LinUCBStrategyBandit(BanditConfig(seed=1))
    for i in range(20):
        b_deg.update(_tel(i + 1, 0.2, 1.0, 5.0, 0.0), "naive_mm", 0.5)
    is_deg, reason = b_deg.detect_degenerate_policy()
    assert is_deg is True and reason is not None and "naive_mm" in reason

    # Check reward clipping bounds extreme spikes cleanly.
    rew = compute_risk_adjusted_reward(
        window_pnl_ticks=10_000.0,
        drawdown_ticks=0.0,
        prev_drawdown_ticks=0.0,
        mean_adverse_markout=0.0,
        end_inventory=0,
    )
    assert rew == 5.0


def test_bandit_checkpoint_save_load_rollback_and_corrupt_rejection(tmp_path: Path) -> None:
    ckpt = tmp_path / "bandit.json"
    b1 = LinUCBStrategyBandit(BanditConfig(seed=9))
    b1.update(_tel(1, 0.25, 1.1, 12.0, 0.0), "adversarial_mm", 0.4)
    b1.save_checkpoint(ckpt, extra_metadata={"version": 1})

    b2 = LinUCBStrategyBandit.load_checkpoint(ckpt)
    b2.update(_tel(2, 0.55, 2.4, 8.0, 15.0), "defensive_wide_mm", 0.7)
    b2.save_checkpoint(ckpt, extra_metadata={"version": 2})

    # Verify backup exists and rollback restores version 1 exact weights.
    restored = LinUCBStrategyBandit.rollback_checkpoint(ckpt)
    assert restored.training_steps == 1
    assert restored.theta_snapshot() == b1.theta_snapshot()

    # Corrupt checkpoint with NaN / bad format must raise ValueError.
    raw = json.loads(ckpt.read_text(encoding="utf-8"))
    raw["b"]["adversarial_mm"][0] = float("nan")
    ckpt.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        LinUCBStrategyBandit.load_checkpoint(ckpt)

    raw["format"] = "bad_format"
    ckpt.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        LinUCBStrategyBandit.load_checkpoint(ckpt)


def test_bandit_freeze_learning_during_eval_and_train_workflow(tmp_path: Path) -> None:
    import importlib.util
    import sys

    script_path = Path(__file__).resolve().parents[1] / "benchmarks" / "train_bandit.py"
    spec = importlib.util.spec_from_file_location("train_bandit_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_bandit_mod"] = mod
    spec.loader.exec_module(mod)

    # Fast 1-epoch train+val run verifying saved checkpoint, metrics JSON, and zero violations.
    report = mod.train_and_validate(
        epochs=1,
        steps_per_phase=80,
        review_interval=40,
        checkpoint_dir=tmp_path,
    )
    assert report["validation_passed"] is True
    assert (tmp_path / "contextual_bandit.json").exists()
    assert (tmp_path / "training_metrics.json").exists()

    loaded = LinUCBStrategyBandit.load_checkpoint(tmp_path / "contextual_bandit.json")
    steps_before = loaded.training_steps
    pulls_before = dict(loaded.pull_counts)

    # Evaluation run with freeze_learning=True must NOT modify weights or pull counts!
    mm_eval = HybridAgenticMarketMaker(
        AgentConfig(agent_id="agentic_bandit_mm"),
        review_interval=40,
        bandit=loaded,
        freeze_learning=True,
    )
    res = run_regime_switching_episode([mm_eval], schedule=default_regime_switch_schedule(80), seed=1500)
    assert res["agentic_bandit_mm"]["invariant_violations"] == 0
    assert loaded.training_steps == steps_before
    assert loaded.pull_counts == pulls_before
