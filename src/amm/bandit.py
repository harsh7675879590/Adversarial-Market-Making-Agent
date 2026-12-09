"""Safe LinUCB Contextual Bandit for market-regime strategy selection.

Learns which approved market-making strategy yields superior risk-adjusted window
reward conditioned on observable numeric market telemetry, while keeping weights
frozen during evaluation and storing integrity-checked JSON checkpoints (no pickle).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
from typing import Any
import numpy as np

from amm.cli import _atomic_write_text

FEATURE_NAMES: tuple[str, ...] = (
    "bias",
    "mean_vpin",
    "max_vpin",
    "norm_sigma",
    "mean_abs_ofi",
    "norm_adverse_markout",
    "norm_max_inventory",
    "norm_drawdown",
)

DEFAULT_ARMS: tuple[str, ...] = (
    "adversarial_mm",
    "defensive_wide_mm",
    "pure_as_mm",
    "naive_mm",
)


@dataclass(frozen=True, slots=True)
class BanditConfig:
    """Hyperparameters and safety bounds for LinUCB training and inference."""

    arms: tuple[str, ...] = DEFAULT_ARMS
    alpha: float = 0.65
    l2_reg: float = 1.0
    seed: int = 42
    max_weight_norm: float = 25.0
    reward_scale: float = 40.0

    def __post_init__(self) -> None:
        if not self.arms or len(set(self.arms)) != len(self.arms):
            raise ValueError("Bandit arms must be non-empty and unique")
        if not math.isfinite(self.alpha) or self.alpha < 0.0:
            raise ValueError(f"alpha must be finite and >= 0, got {self.alpha}")
        if not math.isfinite(self.l2_reg) or self.l2_reg <= 0.0:
            raise ValueError(f"l2_reg must be finite and > 0, got {self.l2_reg}")
        if not math.isfinite(self.max_weight_norm) or self.max_weight_norm <= 0.0:
            raise ValueError("max_weight_norm must be finite and > 0")
        if not math.isfinite(self.reward_scale) or self.reward_scale <= 0.0:
            raise ValueError("reward_scale must be finite and > 0")


def extract_context_features(telemetry: Any) -> np.ndarray:
    """Map observable WindowTelemetry to a bounded 8-D feature vector (no oracle state)."""
    raw_fields = (
        telemetry.mean_vpin,
        telemetry.max_vpin,
        telemetry.mean_sigma_ticks,
        telemetry.mean_abs_ofi,
        telemetry.mean_adverse_markout,
        telemetry.max_abs_inventory,
        telemetry.drawdown_ticks,
    )
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in raw_fields):
        raise ValueError("Non-finite telemetry context detected")

    vals = [
        1.0,
        max(0.0, min(1.0, float(telemetry.mean_vpin))),
        max(0.0, min(1.0, float(telemetry.max_vpin))),
        max(0.0, min(1.0, float(telemetry.mean_sigma_ticks) / 4.0)),
        max(0.0, min(1.0, float(telemetry.mean_abs_ofi))),
        max(0.0, min(1.0, float(telemetry.mean_adverse_markout) / 6.0)),
        max(0.0, min(1.0, float(telemetry.max_abs_inventory) / 40.0)),
        max(0.0, min(1.0, float(telemetry.drawdown_ticks) / 350.0)),
    ]
    return np.asarray(vals, dtype=np.float64)


def compute_risk_adjusted_reward(
    *,
    window_pnl_ticks: float,
    drawdown_ticks: float,
    prev_drawdown_ticks: float,
    mean_adverse_markout: float,
    end_inventory: int,
    reward_scale: float = 40.0,
) -> float:
    """Compute bounded risk-adjusted step-window reward penalizing drawdown spikes and adverse selection."""
    dd_increase = max(0.0, drawdown_ticks - prev_drawdown_ticks)
    inv_penalty = 0.03 * float(end_inventory * end_inventory)
    mk_penalty = 1.5 * max(0.0, mean_adverse_markout - 2.0)
    raw = window_pnl_ticks - 0.20 * dd_increase - mk_penalty - inv_penalty
    if not math.isfinite(raw):
        raise ValueError("Non-finite reward computed")
    return max(-5.0, min(5.0, raw / reward_scale))


@dataclass(frozen=True, slots=True)
class BanditDecision:
    """Structured arm choice and diagnostic UCB scores."""

    arm: str
    ucb_score: float
    expected_reward: float
    uncertainty_bonus: float
    all_scores: dict[str, float]


class LinUCBStrategyBandit:
    """Disjoint LinUCB contextual bandit over approved market-making strategies."""

    def __init__(self, config: BanditConfig | None = None) -> None:
        self.config = config or BanditConfig()
        self.dim = len(FEATURE_NAMES)
        self.rng = np.random.default_rng(self.config.seed)

        self._A: dict[str, np.ndarray] = {
            arm: self.config.l2_reg * np.eye(self.dim, dtype=np.float64)
            for arm in self.config.arms
        }
        self._b: dict[str, np.ndarray] = {
            arm: np.zeros(self.dim, dtype=np.float64)
            for arm in self.config.arms
        }
        self.pull_counts: dict[str, int] = {arm: 0 for arm in self.config.arms}
        self.reward_sums: dict[str, float] = {arm: 0.0 for arm in self.config.arms}
        self.training_steps: int = 0
        self.metadata: dict[str, Any] = {}

    def _theta(self, arm: str) -> np.ndarray:
        return np.linalg.solve(self._A[arm], self._b[arm])

    def theta_snapshot(self) -> dict[str, list[float]]:
        return {arm: [round(float(x), 6) for x in self._theta(arm)] for arm in self.config.arms}

    def select_arm(self, telemetry: Any, *, explore: bool = True) -> BanditDecision:
        """Select highest UCB (training) or greedy expected reward (evaluation) arm cleanly."""
        try:
            x = extract_context_features(telemetry)
        except Exception:
            return BanditDecision(
                arm=self.config.arms[0],
                ucb_score=0.0,
                expected_reward=0.0,
                uncertainty_bonus=0.0,
                all_scores={a: 0.0 for a in self.config.arms},
            )

        alpha = self.config.alpha if explore else 0.0
        scores: dict[str, float] = {}
        expected: dict[str, float] = {}
        bonuses: dict[str, float] = {}

        for arm in self.config.arms:
            A_inv_x = np.linalg.solve(self._A[arm], x)
            theta = np.linalg.solve(self._A[arm], self._b[arm])
            if not np.all(np.isfinite(theta)) or float(np.linalg.norm(theta)) > self.config.max_weight_norm:
                # Reject unstable/degenerate arm weights and fall back to safe default.
                return BanditDecision(
                    arm=self.config.arms[0],
                    ucb_score=0.0,
                    expected_reward=0.0,
                    uncertainty_bonus=0.0,
                    all_scores={a: 0.0 for a in self.config.arms},
                )
            exp_r = float(theta @ x)
            quad = max(0.0, float(x @ A_inv_x))
            bonus = alpha * math.sqrt(quad)
            total = exp_r + bonus
            if not math.isfinite(total):
                return BanditDecision(
                    arm=self.config.arms[0],
                    ucb_score=0.0,
                    expected_reward=0.0,
                    uncertainty_bonus=0.0,
                    all_scores={a: 0.0 for a in self.config.arms},
                )
            scores[arm] = total
            expected[arm] = exp_r
            bonuses[arm] = bonus

        best_score = max(scores.values())
        tied = [arm for arm, sc in scores.items() if abs(sc - best_score) <= 1e-12]
        chosen = tied[int(self.rng.integers(0, len(tied)))] if (explore and len(tied) > 1) else tied[0]

        return BanditDecision(
            arm=chosen,
            ucb_score=scores[chosen],
            expected_reward=expected[chosen],
            uncertainty_bonus=bonuses[chosen],
            all_scores=scores,
        )

    def update(self, telemetry: Any, arm: str, reward: float) -> bool:
        """Update LinUCB sufficient statistics (A_a, b_a). Returns False if rejected as invalid."""
        if arm not in self._A:
            return False
        if not math.isfinite(reward):
            return False
        try:
            x = extract_context_features(telemetry)
        except Exception:
            return False

        self._A[arm] = self._A[arm] + np.outer(x, x)
        self._b[arm] = self._b[arm] + float(reward) * x
        self.pull_counts[arm] += 1
        self.reward_sums[arm] += float(reward)
        self.training_steps += 1
        return True

    def detect_degenerate_policy(self) -> tuple[bool, str | None]:
        """Check weight norms, matrix conditioning, and arm collapse."""
        for arm in self.config.arms:
            theta = self._theta(arm)
            if not np.all(np.isfinite(theta)):
                return True, f"non_finite_weights:{arm}"
            if float(np.linalg.norm(theta)) > self.config.max_weight_norm:
                return True, f"weight_norm_exceeded:{arm}"
            cond = float(np.linalg.cond(self._A[arm]))
            if not math.isfinite(cond) or cond > 1e8:
                return True, f"ill_conditioned_matrix:{arm}"

        total_pulls = sum(self.pull_counts.values())
        if total_pulls >= len(self.config.arms) * 4:
            # Collapse onto a single unprotected non-toxicity arm is degenerate.
            dominant_arm = max(self.pull_counts, key=lambda a: self.pull_counts[a])
            if dominant_arm in ("naive_mm", "pure_as_mm") and self.pull_counts[dominant_arm] / total_pulls > 0.90:
                return True, f"collapsed_onto_unprotected_arm:{dominant_arm}"
        return False, None

    def save_checkpoint(self, path: Path, *, extra_metadata: dict[str, Any] | None = None) -> None:
        """Save model matrices, config, and validation metadata as safe atomic JSON."""
        is_deg, deg_reason = self.detect_degenerate_policy()
        if is_deg:
            raise ValueError(f"Refusing to checkpoint degenerate bandit policy: {deg_reason}")

        if path.exists():
            backup = path.with_suffix(".prev.json")
            shutil.copy2(path, backup)

        payload = {
            "format": "linucb_checkpoint_v1",
            "saved_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "feature_names": list(FEATURE_NAMES),
            "config": asdict(self.config),
            "training_steps": self.training_steps,
            "pull_counts": dict(self.pull_counts),
            "reward_sums": {k: round(v, 6) for k, v in self.reward_sums.items()},
            "A": {arm: mat.tolist() for arm, mat in self._A.items()},
            "b": {arm: vec.tolist() for arm, vec in self._b.items()},
            "theta": self.theta_snapshot(),
            "metadata": extra_metadata if extra_metadata is not None else self.metadata,
        }
        _atomic_write_text(path, json.dumps(payload, indent=2))

    @classmethod
    def load_checkpoint(cls, path: Path) -> LinUCBStrategyBandit:
        """Load and strictly validate a JSON LinUCB checkpoint (supports .prev.json rollback)."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw.get("format") != "linucb_checkpoint_v1":
            raise ValueError(f"Unsupported checkpoint format: {raw.get('format')!r}")
        cfg_raw = raw["config"]
        cfg = BanditConfig(
            arms=tuple(cfg_raw["arms"]),
            alpha=float(cfg_raw["alpha"]),
            l2_reg=float(cfg_raw["l2_reg"]),
            seed=int(cfg_raw["seed"]),
            max_weight_norm=float(cfg_raw["max_weight_norm"]),
            reward_scale=float(cfg_raw["reward_scale"]),
        )
        bandit = cls(cfg)
        bandit.training_steps = int(raw["training_steps"])
        bandit.metadata = dict(raw.get("metadata", {}))
        for arm in cfg.arms:
            A_arr = np.asarray(raw["A"][arm], dtype=np.float64)
            b_arr = np.asarray(raw["b"][arm], dtype=np.float64)
            if A_arr.shape != (bandit.dim, bandit.dim) or b_arr.shape != (bandit.dim,):
                raise ValueError(f"Invalid matrix shapes for arm={arm!r}")
            if not np.all(np.isfinite(A_arr)) or not np.all(np.isfinite(b_arr)):
                raise ValueError(f"Non-finite weights in checkpoint for arm={arm!r}")
            bandit._A[arm] = A_arr
            bandit._b[arm] = b_arr
            bandit.pull_counts[arm] = int(raw["pull_counts"][arm])
            bandit.reward_sums[arm] = float(raw["reward_sums"][arm])

        is_deg, deg_reason = bandit.detect_degenerate_policy()
        if is_deg:
            raise ValueError(f"Loaded checkpoint failed stability check: {deg_reason}")
        return bandit

    @classmethod
    def rollback_checkpoint(cls, path: Path) -> LinUCBStrategyBandit:
        """Restore the previous validated checkpoint (.prev.json) atomically."""
        backup = path.with_suffix(".prev.json")
        if not backup.exists():
            raise FileNotFoundError(f"No rollback checkpoint found at {backup}")
        bandit = cls.load_checkpoint(backup)
        shutil.copy2(backup, path)
        return bandit
