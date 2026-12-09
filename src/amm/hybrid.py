"""Dual-clock Hybrid Agentic Market-Making supervisory system.

Combines a sub-100us deterministic execution plane (ToxicityEstimator + quoting
strategy + RiskGuard) with an asynchronous or periodic 5-agent supervisory plane:
  1. MarketAnalystAgent
  2. StrategySelectionAgent
  3. RiskSupervisorAgent
  4. AdaptiveParameterAgent
  5. PerformanceEvaluationAgent
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
import hashlib
import json
import logging
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable, Protocol

from amm.adversaries import PRESET_REGIMES, RegimeConfig, make_out_of_sample_regime
from amm.orchestrator import AgentDecisionLogEntry, AgentOrchestrator
from amm.risk import RiskGuard
from amm.simulator import run_regime_switching_episode, run_tournament_episode
from amm.strategy import AdversarialMarketMaker
from amm.toxicity import ToxicityEstimator, ToxicitySignals
from amm.types import AgentConfig, Fill, L2Snapshot, QuoteIntent, Trade

logger = logging.getLogger(__name__)

ALLOWED_STRATEGIES = ("adversarial_mm", "defensive_wide_mm", "pure_as_mm", "naive_mm")
ALLOWED_REGIMES = ("benign", "toxic_informed", "flash_crash", "spoofing")


@dataclass(frozen=True, slots=True)
class PolicyEnvelope:
    """Hard numerical bounds and anti-whipsaw controls for agentic policy updates."""

    gamma_range: tuple[float, float] = (0.03, 0.16)
    tox_coeff_range: tuple[float, float] = (8.0, 24.0)
    vpin_def_range: tuple[float, float] = (0.45, 0.72)
    vpin_halt_range: tuple[float, float] = (0.74, 0.90)
    base_qty_range: tuple[int, int] = (2, 6)
    max_rel_step_delta: float = 0.25
    strategy_cooldown_windows: int = 1
    min_switch_confidence: float = 0.60
    rollback_drawdown_delta_ticks: float = 140.0
    rollback_markout_floor_ticks: float = -1.25
    tighten_only_risk: bool = True

    def __post_init__(self) -> None:
        if self.gamma_range[0] <= 0 or self.gamma_range[0] > self.gamma_range[1]:
            raise ValueError("Invalid gamma_range")
        if self.tox_coeff_range[0] < 0 or self.tox_coeff_range[0] > self.tox_coeff_range[1]:
            raise ValueError("Invalid tox_coeff_range")
        if not (0.0 < self.vpin_def_range[0] <= self.vpin_def_range[1] < 1.0):
            raise ValueError("Invalid vpin_def_range")
        if not (0.0 < self.vpin_halt_range[0] <= self.vpin_halt_range[1] <= 1.0):
            raise ValueError("Invalid vpin_halt_range")
        if self.base_qty_range[0] < 1 or self.base_qty_range[0] > self.base_qty_range[1]:
            raise ValueError("Invalid base_qty_range")
        if not (0.0 < self.max_rel_step_delta <= 1.0):
            raise ValueError("max_rel_step_delta must be in (0, 1]")


@dataclass(frozen=True, slots=True)
class WindowTelemetry:
    """Numeric-only market & execution summary consumed by supervisory agents."""

    window_index: int
    start_step: int
    end_step: int
    steps_observed: int
    mean_vpin: float
    max_vpin: float
    mean_sigma_ticks: float
    mean_abs_ofi: float
    mean_adverse_markout: float
    mean_c2t: float
    mean_spread_ticks: float
    end_inventory: int
    max_abs_inventory: int
    window_pnl_ticks: float
    drawdown_ticks: float
    fills_count: int
    active_strategy: str

    def telemetry_hash(self) -> str:
        payload = {
            "window_index": self.window_index,
            "start_step": self.start_step,
            "end_step": self.end_step,
            "mean_vpin": round(self.mean_vpin, 6),
            "max_vpin": round(self.max_vpin, 6),
            "mean_sigma_ticks": round(self.mean_sigma_ticks, 6),
            "mean_abs_ofi": round(self.mean_abs_ofi, 6),
            "mean_adverse_markout": round(self.mean_adverse_markout, 6),
            "mean_c2t": round(self.mean_c2t, 6),
            "end_inventory": self.end_inventory,
            "drawdown_ticks": round(self.drawdown_ticks, 4),
            "window_pnl_ticks": round(self.window_pnl_ticks, 4),
        }
        raw = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class RegimeAssessment:
    regime: str
    confidence: float
    toxicity_score: float
    rationale: str


@dataclass(frozen=True, slots=True)
class StrategySelection:
    strategy_name: str
    rationale: str


@dataclass(frozen=True, slots=True)
class ParameterRecommendation:
    gamma_base: float
    toxicity_spread_coeff: float
    vpin_defensive_threshold: float
    vpin_halt_threshold: float
    base_order_qty: int
    rationale: str


@dataclass(frozen=True, slots=True)
class RiskSupervisionVerdict:
    approved: bool
    force_halt: bool
    max_inventory_cap: int
    max_drawdown_cap: float
    veto_reason: str | None = None


@dataclass(frozen=True, slots=True)
class PerformanceEvaluation:
    window_index: int
    window_pnl_ticks: float
    rolling_sharpe_approx: float
    drawdown_ticks: float
    adverse_markout_ticks: float
    rollback_triggered: bool
    summary: str


@dataclass(frozen=True, slots=True)
class ActivePolicy:
    """Validated quoting policy active on the fast deterministic execution plane."""

    strategy_name: str
    config: AgentConfig
    risk_halt_override: bool = False
    policy_version: int = 0


@dataclass(frozen=True, slots=True)
class PolicyTapeEntry:
    """Immutable audit & deterministic replay record for one supervisory transition."""

    step: int
    window_index: int
    telemetry_hash: str
    regime: str
    confidence: float
    selected_strategy: str
    gamma_base: float
    toxicity_spread_coeff: float
    vpin_defensive_threshold: float
    vpin_halt_threshold: float
    base_order_qty: int
    max_inventory: int
    max_drawdown_ticks: float
    risk_halt_override: bool
    risk_approved: bool
    rollback_triggered: bool
    fallback_used: bool
    policy_version: int


class RoleReasoner(Protocol):
    """Optional external/LLM backend hook returning structured JSON dict for a role."""

    def infer(self, role: str, telemetry: WindowTelemetry, context: dict[str, Any]) -> dict[str, Any]: ...


def _finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _strict_int(val: Any) -> int | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float) and math.isfinite(val) and val.is_integer():
        return int(val)
    return None


def _clamp_relative(candidate: float, current: float, max_rel: float, bounds: tuple[float, float]) -> float:
    lo_step = current * (1.0 - max_rel)
    hi_step = current * (1.0 + max_rel)
    stepped = max(lo_step, min(hi_step, candidate))
    return max(bounds[0], min(bounds[1], stepped))


class MarketAnalystAgent:
    """Classifies market regime & microstructure toxicity from numeric window telemetry."""

    def __init__(self, reasoner: RoleReasoner | None = None) -> None:
        self._reasoner = reasoner

    def analyze(self, telemetry: WindowTelemetry, context: dict[str, Any] | None = None) -> RegimeAssessment:
        if self._reasoner is not None:
            raw = self._reasoner.infer("market_analyst", telemetry, context or {})
            if isinstance(raw, dict):
                regime = raw.get("regime")
                conf = _finite_float(raw.get("confidence"))
                tox = _finite_float(raw.get("toxicity_score"))
                rationale = str(raw.get("rationale", "external_analyst"))[:200]
                if regime in ALLOWED_REGIMES and conf is not None and 0.0 <= conf <= 1.0 and tox is not None:
                    return RegimeAssessment(regime=regime, confidence=conf, toxicity_score=max(0.0, min(1.5, tox)), rationale=rationale)
            raise ValueError("Invalid MarketAnalystAgent payload from reasoner")

        # Calibrated strictly against empirical TUNE_SEEDS (0..5) WindowTelemetry stats:
        #   benign:         vpin~0.240, maxV~0.319, sig~1.28, mk~1.95, ofi~0.209
        #   toxic_informed: vpin~0.346, maxV~0.460, sig~1.93, mk~3.37, ofi~0.277
        #   flash_crash:    vpin~0.539, maxV~0.680, sig~2.26, mk~4.11, ofi~0.363
        #   spoofing:       vpin~0.285, maxV~0.392, sig~2.22, mk~2.84, ofi~0.187
        tox_score = min(1.5, 0.55 * telemetry.mean_vpin + 0.45 * min(1.0, telemetry.mean_adverse_markout / 4.0))
        if (
            telemetry.mean_vpin >= 0.44
            or telemetry.max_vpin >= 0.56
            or (telemetry.mean_sigma_ticks >= 2.25 and telemetry.mean_abs_ofi >= 0.30)
            or telemetry.drawdown_ticks >= 180.0
        ):
            return RegimeAssessment("flash_crash", 0.85, tox_score, "elevated VPIN/OFI/volatility stress")
        if (
            telemetry.mean_vpin >= 0.31
            or (telemetry.max_vpin >= 0.43 and telemetry.mean_abs_ofi >= 0.24)
            or (telemetry.mean_adverse_markout >= 3.2 and telemetry.mean_abs_ofi >= 0.24)
        ):
            return RegimeAssessment("toxic_informed", 0.80, tox_score, "informed order-flow toxicity")
        if telemetry.mean_sigma_ticks >= 1.85 and telemetry.mean_abs_ofi < 0.24:
            return RegimeAssessment("spoofing", 0.75, tox_score, "high touch volatility with balanced OFI")
        return RegimeAssessment("benign", 0.82, tox_score, "calm spread-capture flow")


class StrategySelectionAgent:
    """Selects among registered quoting engines with anti-whipsaw hysteresis."""

    def __init__(self, reasoner: RoleReasoner | None = None) -> None:
        self._reasoner = reasoner

    def select(
        self,
        telemetry: WindowTelemetry,
        assessment: RegimeAssessment,
        current_strategy: str,
        windows_since_switch: int,
        envelope: PolicyEnvelope,
        *,
        regime_perf: dict[str, dict[str, float | int]] | None = None,
    ) -> StrategySelection:
        if self._reasoner is not None:
            raw = self._reasoner.infer(
                "strategy_selector",
                telemetry,
                {
                    "regime": assessment.regime,
                    "confidence": assessment.confidence,
                    "current_strategy": current_strategy,
                    "regime_perf": regime_perf or {},
                },
            )
            if isinstance(raw, dict) and raw.get("strategy_name") in ALLOWED_STRATEGIES:
                target = str(raw["strategy_name"])
                rationale = str(raw.get("rationale", "external_selector"))[:200]
                if target != current_strategy and (
                    windows_since_switch < envelope.strategy_cooldown_windows
                    or assessment.confidence < envelope.min_switch_confidence
                ):
                    return StrategySelection(current_strategy, "hysteresis_hold")
                return StrategySelection(target, rationale)
            raise ValueError("Invalid StrategySelectionAgent payload from reasoner")

        if assessment.regime == "flash_crash":
            target = "defensive_wide_mm"
        elif assessment.regime in ("toxic_informed", "spoofing"):
            target = "adversarial_mm"
        else:
            # In confirmed ultra-calm benign markets, allow fixed-spread naive_mm or pure_as_mm when warranted.
            if telemetry.mean_vpin < 0.18 and telemetry.mean_sigma_ticks < 0.70 and assessment.confidence >= 0.80:
                target = "naive_mm"
            elif telemetry.mean_vpin < 0.20 and telemetry.mean_sigma_ticks < 1.10 and assessment.confidence >= 0.80:
                target = "pure_as_mm"
            else:
                target = "adversarial_mm"
            # Override with regime history if an approved strategy already has strong positive empirical track record.
            if regime_perf and len(regime_perf) >= 2:
                best_strat = max(regime_perf.items(), key=lambda kv: float(kv[1]["mean_pnl_ticks"]))[0]
                if best_strat in ALLOWED_STRATEGIES and float(regime_perf[best_strat]["mean_pnl_ticks"]) > 0:
                    target = best_strat

        if target != current_strategy and (
            windows_since_switch < envelope.strategy_cooldown_windows
            or assessment.confidence < envelope.min_switch_confidence
        ):
            return StrategySelection(current_strategy, "hysteresis_hold")
        return StrategySelection(target, f"regime={assessment.regime}")


class AdaptiveParameterAgent:
    """Recommends bounded quoting parameter updates clamped to PolicyEnvelope."""

    def __init__(self, reasoner: RoleReasoner | None = None) -> None:
        self._reasoner = reasoner

    def propose(
        self,
        telemetry: WindowTelemetry,
        assessment: RegimeAssessment,
        current_config: AgentConfig,
        base_config: AgentConfig,
        envelope: PolicyEnvelope,
    ) -> ParameterRecommendation:
        if self._reasoner is not None:
            raw = self._reasoner.infer(
                "adaptive_parameter",
                telemetry,
                {
                    "regime": assessment.regime,
                    "gamma_base": current_config.gamma_base,
                    "toxicity_spread_coeff": current_config.toxicity_spread_coeff,
                    "vpin_defensive_threshold": current_config.vpin_defensive_threshold,
                    "vpin_halt_threshold": current_config.vpin_halt_threshold,
                    "base_order_qty": current_config.base_order_qty,
                },
            )
            if not isinstance(raw, dict):
                raise ValueError("AdaptiveParameterAgent payload must be dict")
            g = _finite_float(raw.get("gamma_base"))
            tc = _finite_float(raw.get("toxicity_spread_coeff"))
            vd = _finite_float(raw.get("vpin_defensive_threshold"))
            vh = _finite_float(raw.get("vpin_halt_threshold"))
            qty = _strict_int(raw.get("base_order_qty"))
            if g is None or tc is None or vd is None or vh is None or qty is None:
                raise ValueError("Invalid AdaptiveParameterAgent numeric fields")
            rationale = str(raw.get("rationale", "external_adaptive"))[:200]
        else:
            if assessment.regime == "flash_crash":
                g, tc, vd, vh, qty = 0.105, 20.0, 0.50, 0.78, max(2, base_config.base_order_qty - 1)
                rationale = "widen spreads and increase inventory urgency under flash stress"
            elif assessment.regime == "toxic_informed":
                g, tc, vd, vh, qty = 0.080, 17.5, 0.54, 0.80, max(2, base_config.base_order_qty - 1)
                rationale = "tighten VPIN sensitivity under informed pressure"
            elif assessment.regime == "spoofing":
                g, tc, vd, vh, qty = 0.068, 15.0, 0.58, 0.82, base_config.base_order_qty
                rationale = "defend against fleeting liquidity traps"
            else:
                g, tc, vd, vh, qty = (
                    base_config.gamma_base,
                    max(11.0, base_config.toxicity_spread_coeff * 0.85),
                    0.60,
                    0.84,
                    base_config.base_order_qty,
                )
                rationale = "capture spread competitively in benign flow without oversizing"

        rel = envelope.max_rel_step_delta
        gamma_clamped = _clamp_relative(g, current_config.gamma_base, rel, envelope.gamma_range)
        tox_clamped = _clamp_relative(tc, current_config.toxicity_spread_coeff, rel, envelope.tox_coeff_range)
        vdef_clamped = _clamp_relative(vd, current_config.vpin_defensive_threshold, rel, envelope.vpin_def_range)
        vhalt_clamped = _clamp_relative(vh, current_config.vpin_halt_threshold, rel, envelope.vpin_halt_range)
        if vdef_clamped >= vhalt_clamped - 0.04:
            vhalt_clamped = min(envelope.vpin_halt_range[1], max(envelope.vpin_halt_range[0], vdef_clamped + 0.05))
            if vdef_clamped >= vhalt_clamped:
                vdef_clamped = max(envelope.vpin_def_range[0], vhalt_clamped - 0.05)

        lo_q = max(envelope.base_qty_range[0], current_config.base_order_qty - 1)
        hi_q = min(envelope.base_qty_range[1], base_config.max_order_qty, current_config.base_order_qty + 1)
        qty_clamped = max(lo_q, min(hi_q, qty))

        return ParameterRecommendation(
            gamma_base=gamma_clamped,
            toxicity_spread_coeff=tox_clamped,
            vpin_defensive_threshold=vdef_clamped,
            vpin_halt_threshold=vhalt_clamped,
            base_order_qty=qty_clamped,
            rationale=rationale,
        )


class RiskSupervisorAgent:
    """Tighten-only risk observer keeping deterministic RiskGuard ceilings supreme."""

    def __init__(self, reasoner: RoleReasoner | None = None) -> None:
        self._reasoner = reasoner

    def review(
        self,
        telemetry: WindowTelemetry,
        assessment: RegimeAssessment,
        proposal: ParameterRecommendation,
        base_config: AgentConfig,
        envelope: PolicyEnvelope,
    ) -> RiskSupervisionVerdict:
        proposed_inv_cap = base_config.max_inventory
        proposed_dd_cap = base_config.max_drawdown_ticks
        force_halt = False
        approved = True
        veto_reason: str | None = None

        if self._reasoner is not None:
            raw = self._reasoner.infer(
                "risk_supervisor",
                telemetry,
                {
                    "regime": assessment.regime,
                    "drawdown_ticks": telemetry.drawdown_ticks,
                    "q_max": base_config.max_inventory,
                    "max_drawdown_ticks": base_config.max_drawdown_ticks,
                },
            )
            if not isinstance(raw, dict) or not isinstance(raw.get("approved", True), bool):
                raise ValueError("Invalid RiskSupervisorAgent payload from reasoner")
            approved = bool(raw.get("approved", True))
            force_halt = bool(raw.get("force_halt", False))
            raw_inv = raw.get("max_inventory_cap")
            raw_dd = raw.get("max_drawdown_cap")
            req_inv = base_config.max_inventory if raw_inv is None else _strict_int(raw_inv)
            req_dd = base_config.max_drawdown_ticks if raw_dd is None else _finite_float(raw_dd)
            if req_inv is None or req_inv < 0 or (req_inv == 0 and not force_halt) or req_dd is None or req_dd <= 0:
                raise ValueError("Invalid risk caps from RiskSupervisorAgent")
            if req_inv == 0 and force_halt:
                req_inv = base_config.max_inventory
            if envelope.tighten_only_risk:
                if req_inv > base_config.max_inventory or req_dd > base_config.max_drawdown_ticks:
                    veto_reason = "attempted_risk_relaxation_rejected"
                    proposed_inv_cap = base_config.max_inventory
                    proposed_dd_cap = base_config.max_drawdown_ticks
                else:
                    proposed_inv_cap = req_inv
                    proposed_dd_cap = req_dd
            if not approved and veto_reason is None:
                veto_reason = str(raw.get("veto_reason", "external_risk_veto"))[:200]
        else:
            if telemetry.drawdown_ticks >= 0.85 * base_config.max_drawdown_ticks:
                force_halt = True
                approved = False
                veto_reason = "approaching_drawdown_cap"
            elif assessment.regime == "flash_crash" and telemetry.max_abs_inventory >= int(0.80 * base_config.max_inventory):
                proposed_inv_cap = max(base_config.max_order_qty, int(0.75 * base_config.max_inventory))
                veto_reason = "tightened_inventory_cap_under_flash_crash"

        return RiskSupervisionVerdict(
            approved=approved,
            force_halt=force_halt,
            max_inventory_cap=min(proposed_inv_cap, base_config.max_inventory),
            max_drawdown_cap=min(proposed_dd_cap, base_config.max_drawdown_ticks),
            veto_reason=veto_reason,
        )


class PerformanceEvaluationAgent:
    """Assesses rolling window execution metrics and triggers auto-rollback on decay."""

    def evaluate(
        self,
        telemetry: WindowTelemetry,
        pnl_history: list[float],
        promotion_drawdown_baseline: float | None,
        is_adapted: bool,
        envelope: PolicyEnvelope,
    ) -> PerformanceEvaluation:
        recent = pnl_history[-8:] if pnl_history else [telemetry.window_pnl_ticks]
        mean_w = sum(recent) / len(recent)
        if len(recent) > 1:
            var_w = sum((x - mean_w) ** 2 for x in recent) / (len(recent) - 1)
            std_w = math.sqrt(var_w)
            sharpe = (mean_w / std_w) * math.sqrt(len(recent)) if std_w > 1e-12 else 0.0
        else:
            sharpe = 0.0

        dd_delta = (telemetry.drawdown_ticks - promotion_drawdown_baseline) if promotion_drawdown_baseline is not None else 0.0
        rollback = bool(
            is_adapted
            and (
                dd_delta >= envelope.rollback_drawdown_delta_ticks
                or telemetry.mean_adverse_markout <= envelope.rollback_markout_floor_ticks
            )
        )
        summary = (
            f"w={telemetry.window_index} pnl={telemetry.window_pnl_ticks:+.1f} "
            f"dd={telemetry.drawdown_ticks:.1f} mk={telemetry.mean_adverse_markout:+.2f} rollback={rollback}"
        )
        return PerformanceEvaluation(
            window_index=telemetry.window_index,
            window_pnl_ticks=telemetry.window_pnl_ticks,
            rolling_sharpe_approx=sharpe,
            drawdown_ticks=telemetry.drawdown_ticks,
            adverse_markout_ticks=telemetry.mean_adverse_markout,
            rollback_triggered=rollback,
            summary=summary,
        )


def _shadow_validate_config(candidate: AgentConfig) -> bool:
    """Fast deterministic sandbox sanity gate verifying zero safety invariant breaches."""
    try:
        probe_regime = replace(PRESET_REGIMES["toxic_informed"], steps=120)
        res = run_tournament_episode(
            [AdversarialMarketMaker(replace(candidate, agent_id="shadow_probe"))],
            regime=probe_regime,
            seed=951,
            agent_config=candidate,
        )
        rec = res["shadow_probe"]
        return rec["invariant_violations"] == 0 and math.isfinite(rec["pnl_ticks"])
    except Exception:
        return False


class HybridAgenticMarketMaker:
    """Dual-clock MarketMakerStrategy combining fast deterministic quoting with 5-agent supervision."""

    def __init__(
        self,
        base_config: AgentConfig | None = None,
        envelope: PolicyEnvelope | None = None,
        *,
        review_interval: int = 100,
        async_supervision: bool = False,
        shadow_validate: bool = False,
        replay_tape: tuple[PolicyTapeEntry, ...] | None = None,
        analyst: MarketAnalystAgent | None = None,
        selector: StrategySelectionAgent | None = None,
        risk_supervisor: RiskSupervisorAgent | None = None,
        param_agent: AdaptiveParameterAgent | None = None,
        perf_agent: PerformanceEvaluationAgent | None = None,
        shadow_validator: Callable[[AgentConfig], bool] | None = None,
        freeze_learning: bool = False,
        learner_hook: Callable[[Any, str, str, Any], None] | None = None,
        supervisory_timeout_ms: float = 15_000.0,
    ) -> None:
        if review_interval < 10:
            raise ValueError(f"review_interval must be >= 10, got {review_interval}")
        self.base_config = base_config or AgentConfig(agent_id="hybrid_agentic_mm")
        self.envelope = envelope or PolicyEnvelope()
        self.review_interval = review_interval
        self.async_supervision = async_supervision
        self.shadow_validate = shadow_validate
        self._replay_by_step: dict[int, PolicyTapeEntry] = (
            {entry.step: entry for entry in replay_tape} if replay_tape else {}
        )

        self.analyst = analyst or MarketAnalystAgent()
        self.selector = selector or StrategySelectionAgent()
        self.risk_supervisor = risk_supervisor or RiskSupervisorAgent()
        self.param_agent = param_agent or AdaptiveParameterAgent()
        self.perf_agent = perf_agent or PerformanceEvaluationAgent()
        self._shadow_validator = shadow_validator or _shadow_validate_config
        self.orchestrator = AgentOrchestrator(
            base_config=self.base_config,
            envelope=self.envelope,
            analyst=self.analyst,
            selector=self.selector,
            param_agent=self.param_agent,
            risk_supervisor=self.risk_supervisor,
            perf_agent=self.perf_agent,
            shadow_validate=self.shadow_validate,
            shadow_validator=self._shadow_validator,
            supervisory_timeout_ms=supervisory_timeout_ms,
            freeze_learning=freeze_learning,
            learner_hook=learner_hook,
            make_active_policy=ActivePolicy,
            make_tape_entry=PolicyTapeEntry,
        )

        self._lock = threading.RLock()
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="amm-supervisor")
            if async_supervision and not replay_tape
            else None
        )
        self._pending_future: Future[tuple[WindowTelemetry, ActivePolicy, PolicyTapeEntry, PerformanceEvaluation, AgentDecisionLogEntry, float]] | None = None
        self.reset()

    @property
    def agent_id(self) -> str:
        return self.base_config.agent_id

    def reset(self) -> None:
        with self._lock:
            if self._pending_future is not None:
                self._pending_future.cancel()
                self._pending_future = None
            self.toxicity = ToxicityEstimator(self.base_config)
            self._local_guard = RiskGuard(self.base_config)
            self._as_prev_mid: float | None = None
            self._as_sigma_sq: float = 1.0

            self._active_policy = ActivePolicy(strategy_name="adversarial_mm", config=self.base_config, policy_version=0)
            self._step_count = 0
            self._window_index = 0
            self._windows_since_switch = self.envelope.strategy_cooldown_windows
            self._promotion_dd_baseline: float | None = None

            self._policy_tape: list[PolicyTapeEntry] = []
            self._decision_log: list[AgentDecisionLogEntry] = []
            self._evaluations: list[PerformanceEvaluation] = []
            self._window_pnls: list[float] = []
            self._supervisory_latencies_ms: list[float] = []
            self._regime_counts: dict[str, int] = {}
            self.strategy_switches = 0
            self.rollback_count = 0
            self.veto_count = 0
            self.fallback_count = 0
            self.conflicts_resolved = 0
            self.orchestrator.reset()
            self._reset_window_accumulators(start_equity=0.0, start_step=1)

    def close(self) -> None:
        """Shut down async supervisory executor cleanly without leaving orphan worker threads."""
        with self._lock:
            if self._pending_future is not None:
                self._pending_future.cancel()
                self._pending_future = None
            if self._executor is not None:
                self._executor.shutdown(wait=True)
                self._executor = None

    def _reset_window_accumulators(self, start_equity: float, start_step: int) -> None:
        self._w_start_step = start_step
        self._w_start_equity = start_equity
        self._w_steps = 0
        self._w_vpin_sum = 0.0
        self._w_vpin_max = 0.0
        self._w_sigma_sum = 0.0
        self._w_ofi_sum = 0.0
        self._w_mk_sum = 0.0
        self._w_c2t_sum = 0.0
        self._w_spread_sum = 0.0
        self._w_spread_count = 0
        self._w_max_abs_inv = 0
        self._w_fills = 0

    def supervisory_diagnostics(self) -> dict[str, Any]:
        with self._lock:
            lats = self._supervisory_latencies_ms
            avg_lat = (sum(lats) / len(lats)) if lats else 0.0
            max_lat = max(lats) if lats else 0.0
            return {
                "agent_id": self.agent_id,
                "active_strategy": self._active_policy.strategy_name,
                "policy_version": self._active_policy.policy_version,
                "active_gamma_base": self._active_policy.config.gamma_base,
                "active_toxicity_coeff": self._active_policy.config.toxicity_spread_coeff,
                "active_vpin_def": self._active_policy.config.vpin_defensive_threshold,
                "strategy_switches": self.strategy_switches,
                "rollback_count": self.rollback_count,
                "veto_count": self.veto_count,
                "fallback_count": self.fallback_count,
                "conflicts_resolved": self.conflicts_resolved,
                "supervisory_avg_ms": round(avg_lat, 4),
                "supervisory_max_ms": round(max_lat, 4),
                "regime_counts": dict(self._regime_counts),
                "regime_performance": self.orchestrator.regime_tracker.snapshot(),
                "policy_tape_len": len(self._policy_tape),
                "policy_tape": tuple(self._policy_tape),
                "decision_log": tuple(self._decision_log),
                "evaluations": tuple(self._evaluations),
            }

    def export_decision_log(self, out_path: Path) -> None:
        """Persist structured orchestration decision log atomically as JSON."""
        from amm.cli import _atomic_write_text

        with self._lock:
            payload = {
                "agent_id": self.agent_id,
                "diagnostics": {
                    k: v
                    for k, v in self.supervisory_diagnostics().items()
                    if k not in ("policy_tape", "decision_log", "evaluations")
                },
                "decisions": [entry.to_dict() for entry in self._decision_log],
            }
        _atomic_write_text(out_path, json.dumps(payload, indent=2))

    def on_step(
        self,
        snapshot: L2Snapshot,
        recent_trades: tuple[Trade, ...],
        recent_fills: tuple[Fill, ...],
        inventory: int,
        equity_ticks: float,
        drawdown_ticks: float,
        cancel_to_trade_ratio: float,
    ) -> QuoteIntent:
        # Collect any completed async supervisory transition non-blockingly.
        if self._pending_future is not None and self._pending_future.done():
            self._consume_async_future()

        with self._lock:
            policy = self._active_policy

        self._step_count += 1
        # Keep ToxicityEstimator updated with active policy thresholds so strategy switches never cold-start.
        self.toxicity.config = policy.config
        sig = self.toxicity.update(
            snapshot=snapshot,
            recent_trades=recent_trades,
            recent_fills=recent_fills,
            cancel_to_trade_ratio=cancel_to_trade_ratio,
        )

        # Accumulate lightweight telemetry for the supervisory window.
        self._w_steps += 1
        self._w_vpin_sum += sig.vpin
        self._w_vpin_max = max(self._w_vpin_max, sig.vpin)
        self._w_sigma_sum += sig.sigma_ticks
        self._w_ofi_sum += abs(sig.ofi_ewma)
        self._w_mk_sum += sig.adverse_markout_ticks
        self._w_c2t_sum += cancel_to_trade_ratio if math.isfinite(cancel_to_trade_ratio) else 0.0
        if snapshot.spread_ticks is not None:
            self._w_spread_sum += snapshot.spread_ticks
            self._w_spread_count += 1
        self._w_max_abs_inv = max(self._w_max_abs_inv, abs(inventory))
        self._w_fills += len(recent_fills)

        # Deterministic replay mode overrides supervisory inference at exact recorded steps.
        if self._replay_by_step:
            tape_entry = self._replay_by_step.get(self._step_count)
            if tape_entry is not None:
                self._apply_replay_entry(tape_entry)
                with self._lock:
                    policy = self._active_policy
        elif self._w_steps >= self.review_interval:
            self._trigger_supervisory_cycle(inventory=inventory, equity_ticks=equity_ticks, drawdown_ticks=drawdown_ticks)
            with self._lock:
                policy = self._active_policy

        if policy.risk_halt_override:
            return QuoteIntent(bid_ticks=None, bid_qty=0, ask_ticks=None, ask_qty=0, cancel_existing=True, reason="supervisor_risk_halt")

        raw_quote = self._compute_fast_quote(
            policy=policy,
            sig=sig,
            snapshot=snapshot,
            inventory=inventory,
        )
        if snapshot.mid_ticks is None:
            return raw_quote
        self._local_guard.config = policy.config
        return self._local_guard.sanitize(
            raw_quote,
            inventory=inventory,
            reference_mid_ticks=snapshot.mid_ticks,
            drawdown_ticks=drawdown_ticks,
            best_bid=snapshot.best_bid,
            best_ask=snapshot.best_ask,
        )

    def _compute_fast_quote(
        self,
        *,
        policy: ActivePolicy,
        sig: ToxicitySignals,
        snapshot: L2Snapshot,
        inventory: int,
    ) -> QuoteIntent:
        cfg = policy.config
        mid = snapshot.mid_ticks
        if mid is None:
            return QuoteIntent(bid_ticks=None, bid_qty=0, ask_ticks=None, ask_qty=0, reason="no_reference_price")

        if self._as_prev_mid is not None:
            ret = max(-25.0, min(25.0, mid - self._as_prev_mid))
            self._as_sigma_sq = 0.88 * self._as_sigma_sq + 0.12 * (ret * ret)
        self._as_prev_mid = mid

        if policy.strategy_name == "naive_mm":
            half_sp = max(2, int(round(cfg.min_half_spread_ticks)))
            bid_ticks = max(1, int(math.floor(mid - half_sp)))
            ask_ticks = max(bid_ticks + 1, int(math.ceil(mid + half_sp)))
            return QuoteIntent(
                bid_ticks=bid_ticks,
                bid_qty=cfg.base_order_qty,
                ask_ticks=ask_ticks,
                ask_qty=cfg.base_order_qty,
                reason="hybrid_naive",
                telemetry=AdversarialMarketMaker._telemetry(sig, mid, float(half_sp), float(half_sp)),
            )

        if policy.strategy_name == "pure_as_mm":
            gamma = cfg.gamma_base
            tau = cfg.horizon_steps
            reservation = mid - inventory * gamma * self._as_sigma_sq * tau
            half_spread = max(
                cfg.min_half_spread_ticks,
                0.5 * gamma * self._as_sigma_sq * tau + (1.0 / gamma) * math.log(1.0 + gamma / cfg.kappa_default),
            )
            bid_ticks = max(1, int(math.floor(reservation - half_spread)))
            ask_ticks = max(bid_ticks + 1, int(math.ceil(reservation + half_spread)))
            if snapshot.best_ask is not None and bid_ticks >= snapshot.best_ask:
                bid_ticks = max(1, snapshot.best_ask - 1)
            if snapshot.best_bid is not None and ask_ticks <= snapshot.best_bid:
                ask_ticks = snapshot.best_bid + 1
            if bid_ticks >= ask_ticks:
                ask_ticks = bid_ticks + 1
            return QuoteIntent(
                bid_ticks=bid_ticks,
                bid_qty=cfg.base_order_qty,
                ask_ticks=ask_ticks,
                ask_qty=cfg.base_order_qty,
                reason="hybrid_pure_as",
                telemetry=AdversarialMarketMaker._telemetry(sig, reservation, half_spread, half_spread),
            )

        # Both adversarial_mm and defensive_wide_mm use the toxicity-aware Avellaneda-Stoikov kernel.
        ref_price = snapshot.microprice_ticks or mid
        fair_anchor = mid + sig.spoof_dampening * (ref_price - mid)
        fair_estimate = fair_anchor + 0.65 * sig.spoof_dampening * sig.ofi_ewma * sig.sigma_ticks

        inv_ratio = abs(inventory) / float(max(1, cfg.max_inventory))
        gamma_eff = cfg.gamma_base * (1.0 + cfg.inventory_risk_accel * (inv_ratio * inv_ratio))
        sigma_sq = sig.sigma_ticks * sig.sigma_ticks
        tau = cfg.horizon_steps

        reservation_price = fair_estimate - inventory * gamma_eff * sigma_sq * tau
        kappa = max(0.35, cfg.kappa_default / (1.0 + 0.6 * sig.composite_toxicity))
        as_half_spread = 0.5 * gamma_eff * sigma_sq * tau + (1.0 / gamma_eff) * math.log(1.0 + gamma_eff / kappa)

        tox_mult = 1.25 if policy.strategy_name == "defensive_wide_mm" else 1.0
        toxicity_penalty = cfg.toxicity_spread_coeff * tox_mult * max(0.0, sig.composite_toxicity - 0.38)
        markout_penalty = 0.85 * sig.adverse_markout_ticks
        base_half_spread = max(
            cfg.min_half_spread_ticks,
            min(cfg.max_half_spread_ticks, as_half_spread + toxicity_penalty + markout_penalty),
        )

        dir_pressure = sig.ofi_ewma * sig.composite_toxicity
        ask_asym = cfg.asymmetry_coeff * max(0.0, dir_pressure) * sig.sigma_ticks
        bid_asym = cfg.asymmetry_coeff * max(0.0, -dir_pressure) * sig.sigma_ticks
        bid_half = min(cfg.max_half_spread_ticks * 1.5, base_half_spread + bid_asym)
        ask_half = min(cfg.max_half_spread_ticks * 1.5, base_half_spread + ask_asym)

        bid_ticks = max(1, int(math.floor(reservation_price - bid_half)))
        ask_ticks = max(bid_ticks + 1, int(math.ceil(reservation_price + ask_half)))

        size_scale = 0.75 if policy.strategy_name == "defensive_wide_mm" else 1.0
        reason = "hybrid_defensive_wide" if policy.strategy_name == "defensive_wide_mm" else "hybrid_adversarial"
        if sig.vpin >= cfg.vpin_halt_threshold:
            reason = "vpin_circuit_breaker"
            if inventory > 0:
                return QuoteIntent(None, 0, ask_ticks, min(cfg.base_order_qty, inventory), reason=reason, telemetry=AdversarialMarketMaker._telemetry(sig, reservation_price, bid_half, ask_half))
            if inventory < 0:
                return QuoteIntent(bid_ticks, min(cfg.base_order_qty, -inventory), None, 0, reason=reason, telemetry=AdversarialMarketMaker._telemetry(sig, reservation_price, bid_half, ask_half))
            return QuoteIntent(None, 0, None, 0, reason=reason, telemetry=AdversarialMarketMaker._telemetry(sig, reservation_price, bid_half, ask_half))
        elif sig.vpin >= cfg.vpin_defensive_threshold or sig.adverse_markout_ticks >= 1.5:
            size_scale = min(size_scale, 0.5)
            reason = "defensive_toxic_flow"

        long_scale = max(0.0, 1.0 - max(0, inventory) / float(cfg.max_inventory))
        short_scale = max(0.0, 1.0 - max(0, -inventory) / float(cfg.max_inventory))
        bid_qty = max(1, int(round(cfg.base_order_qty * size_scale * (0.35 + 0.65 * long_scale))))
        ask_qty = max(1, int(round(cfg.base_order_qty * size_scale * (0.35 + 0.65 * short_scale))))

        if snapshot.best_ask is not None and bid_ticks >= snapshot.best_ask:
            bid_ticks = max(1, snapshot.best_ask - 1)
        if snapshot.best_bid is not None and ask_ticks <= snapshot.best_bid:
            ask_ticks = snapshot.best_bid + 1
        if bid_ticks >= ask_ticks:
            ask_ticks = bid_ticks + 1

        return QuoteIntent(
            bid_ticks=bid_ticks,
            bid_qty=bid_qty,
            ask_ticks=ask_ticks,
            ask_qty=ask_qty,
            cancel_existing=True,
            reason=reason,
            telemetry=AdversarialMarketMaker._telemetry(sig, reservation_price, bid_half, ask_half),
        )

    def _build_window_telemetry(self, inventory: int, equity_ticks: float, drawdown_ticks: float) -> WindowTelemetry:
        n = max(1, self._w_steps)
        self._window_index += 1
        win_pnl = equity_ticks - self._w_start_equity
        with self._lock:
            active_strat = self._active_policy.strategy_name
        telemetry = WindowTelemetry(
            window_index=self._window_index,
            start_step=self._w_start_step,
            end_step=self._step_count,
            steps_observed=self._w_steps,
            mean_vpin=self._w_vpin_sum / n,
            max_vpin=self._w_vpin_max,
            mean_sigma_ticks=self._w_sigma_sum / n,
            mean_abs_ofi=self._w_ofi_sum / n,
            mean_adverse_markout=self._w_mk_sum / n,
            mean_c2t=self._w_c2t_sum / n,
            mean_spread_ticks=(self._w_spread_sum / self._w_spread_count) if self._w_spread_count > 0 else 2.0,
            end_inventory=inventory,
            max_abs_inventory=self._w_max_abs_inv,
            window_pnl_ticks=win_pnl,
            drawdown_ticks=drawdown_ticks,
            fills_count=self._w_fills,
            active_strategy=active_strat,
        )
        self._reset_window_accumulators(start_equity=equity_ticks, start_step=self._step_count + 1)
        return telemetry

    def _trigger_supervisory_cycle(self, *, inventory: int, equity_ticks: float, drawdown_ticks: float) -> None:
        telemetry = self._build_window_telemetry(inventory, equity_ticks, drawdown_ticks)
        if self._executor is not None:
            if self._pending_future is None:
                with self._lock:
                    policy_snap = self._active_policy
                    pnl_hist_snap = list(self._window_pnls)
                    promo_dd = self._promotion_dd_baseline
                    since_sw = self._windows_since_switch
                self._pending_future = self._executor.submit(
                    self._timed_supervisory_dag, telemetry, policy_snap, pnl_hist_snap, promo_dd, since_sw
                )
            return

        with self._lock:
            policy_snap = self._active_policy
            pnl_hist_snap = list(self._window_pnls)
            promo_dd = self._promotion_dd_baseline
            since_sw = self._windows_since_switch
        telemetry, new_policy, tape_entry, evaluation, log_entry, elapsed_ms = self._timed_supervisory_dag(
            telemetry, policy_snap, pnl_hist_snap, promo_dd, since_sw
        )
        with self._lock:
            self._supervisory_latencies_ms.append(elapsed_ms)
        self._commit_supervisory_outcome(telemetry, new_policy, tape_entry, evaluation, log_entry)

    def _timed_supervisory_dag(
        self,
        telemetry: WindowTelemetry,
        current_policy: ActivePolicy,
        pnl_history: list[float],
        promotion_dd_baseline: float | None,
        windows_since_switch: int,
    ) -> tuple[WindowTelemetry, ActivePolicy, PolicyTapeEntry, PerformanceEvaluation, AgentDecisionLogEntry, float]:
        t0 = time.perf_counter()
        telemetry_out, new_policy, tape_entry, evaluation, log_entry = self.orchestrator.run_cycle(
            telemetry=telemetry,
            current_policy=current_policy,
            pnl_history=pnl_history,
            promotion_dd_baseline=promotion_dd_baseline,
            windows_since_switch=windows_since_switch,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return telemetry_out, new_policy, tape_entry, evaluation, log_entry, elapsed_ms

    def _consume_async_future(self) -> None:
        fut = self._pending_future
        self._pending_future = None
        if fut is None:
            return
        try:
            telemetry, new_policy, tape_entry, evaluation, log_entry, elapsed_ms = fut.result()
            with self._lock:
                self._supervisory_latencies_ms.append(elapsed_ms)
            self._commit_supervisory_outcome(telemetry, new_policy, tape_entry, evaluation, log_entry)
        except Exception:
            logger.exception("Async supervisory cycle failed; keeping existing policy")
            with self._lock:
                self.fallback_count += 1

    def _commit_supervisory_outcome(
        self,
        telemetry: WindowTelemetry,
        new_policy: ActivePolicy,
        tape_entry: PolicyTapeEntry,
        evaluation: PerformanceEvaluation,
        log_entry: AgentDecisionLogEntry,
    ) -> None:
        with self._lock:
            prev_strat = self._active_policy.strategy_name
            self._window_pnls.append(telemetry.window_pnl_ticks)
            self._evaluations.append(evaluation)
            self._decision_log.append(log_entry)
            if log_entry.conflict_resolution:
                self.conflicts_resolved += 1
            if tape_entry.fallback_used:
                self.fallback_count += 1
            if not tape_entry.risk_approved:
                self.veto_count += 1
            if evaluation.rollback_triggered:
                self.rollback_count += 1
                self._promotion_dd_baseline = None
            elif new_policy.policy_version != self._active_policy.policy_version and (
                new_policy.strategy_name != "adversarial_mm" or new_policy.config != self.base_config
            ):
                self._promotion_dd_baseline = telemetry.drawdown_ticks

            if new_policy.strategy_name != prev_strat:
                self._windows_since_switch = 0
                self.strategy_switches += 1
            else:
                self._windows_since_switch += 1

            self._regime_counts[tape_entry.regime] = self._regime_counts.get(tape_entry.regime, 0) + 1
            self._local_guard.config = new_policy.config
            self._active_policy = new_policy
            self._policy_tape.append(tape_entry)

    def _run_supervisory_dag(
        self,
        telemetry: WindowTelemetry,
        current_policy: ActivePolicy,
        pnl_history: list[float],
        promotion_dd_baseline: float | None,
        windows_since_switch: int,
    ) -> tuple[WindowTelemetry, ActivePolicy, PolicyTapeEntry, PerformanceEvaluation]:
        is_adapted = (
            current_policy.strategy_name != "adversarial_mm"
            or current_policy.config != self.base_config
        )
        evaluation = self.perf_agent.evaluate(
            telemetry=telemetry,
            pnl_history=pnl_history + [telemetry.window_pnl_ticks],
            promotion_drawdown_baseline=promotion_dd_baseline,
            is_adapted=is_adapted,
            envelope=self.envelope,
        )

        # Auto-rollback overrides adaptation cleanly on post-promotion degradation.
        if evaluation.rollback_triggered:
            next_version = current_policy.policy_version + 1
            rolled = ActivePolicy(strategy_name="adversarial_mm", config=self.base_config, policy_version=next_version)
            tape = PolicyTapeEntry(
                step=telemetry.end_step,
                window_index=telemetry.window_index,
                telemetry_hash=telemetry.telemetry_hash(),
                regime="rollback",
                confidence=1.0,
                selected_strategy=rolled.strategy_name,
                gamma_base=rolled.config.gamma_base,
                toxicity_spread_coeff=rolled.config.toxicity_spread_coeff,
                vpin_defensive_threshold=rolled.config.vpin_defensive_threshold,
                vpin_halt_threshold=rolled.config.vpin_halt_threshold,
                base_order_qty=rolled.config.base_order_qty,
                max_inventory=rolled.config.max_inventory,
                max_drawdown_ticks=rolled.config.max_drawdown_ticks,
                risk_halt_override=rolled.risk_halt_override,
                risk_approved=True,
                rollback_triggered=True,
                fallback_used=False,
                policy_version=next_version,
            )
            return telemetry, rolled, tape, evaluation

        fallback_used = False
        try:
            full_ctx = {
                "current_strategy": current_policy.strategy_name,
                "gamma_base": current_policy.config.gamma_base,
                "toxicity_spread_coeff": current_policy.config.toxicity_spread_coeff,
                "vpin_defensive_threshold": current_policy.config.vpin_defensive_threshold,
                "vpin_halt_threshold": current_policy.config.vpin_halt_threshold,
                "base_order_qty": current_policy.config.base_order_qty,
                "q_max": self.base_config.max_inventory,
                "max_drawdown_ticks": self.base_config.max_drawdown_ticks,
            }
            assessment = self.analyst.analyze(telemetry, context=full_ctx)
            selection = self.selector.select(telemetry, assessment, current_policy.strategy_name, windows_since_switch, self.envelope)
            proposal = self.param_agent.propose(telemetry, assessment, current_policy.config, self.base_config, self.envelope)
            verdict = self.risk_supervisor.review(telemetry, assessment, proposal, self.base_config, self.envelope)

            candidate_cfg = replace(
                self.base_config,
                gamma_base=proposal.gamma_base,
                toxicity_spread_coeff=proposal.toxicity_spread_coeff,
                vpin_defensive_threshold=proposal.vpin_defensive_threshold,
                vpin_halt_threshold=proposal.vpin_halt_threshold,
                base_order_qty=proposal.base_order_qty,
                max_inventory=verdict.max_inventory_cap,
                max_drawdown_ticks=verdict.max_drawdown_cap,
            )

            if self.shadow_validate and not self._shadow_validator(candidate_cfg):
                raise ValueError("Shadow validation gate rejected candidate policy")

            next_version = current_policy.policy_version + 1
            if not verdict.approved:
                next_policy = ActivePolicy(
                    strategy_name=current_policy.strategy_name,
                    config=replace(
                        current_policy.config,
                        max_inventory=verdict.max_inventory_cap,
                        max_drawdown_ticks=verdict.max_drawdown_cap,
                    ),
                    risk_halt_override=verdict.force_halt,
                    policy_version=next_version,
                )
            else:
                next_policy = ActivePolicy(
                    strategy_name=selection.strategy_name,
                    config=candidate_cfg,
                    risk_halt_override=verdict.force_halt,
                    policy_version=next_version,
                )

            tape = PolicyTapeEntry(
                step=telemetry.end_step,
                window_index=telemetry.window_index,
                telemetry_hash=telemetry.telemetry_hash(),
                regime=assessment.regime,
                confidence=assessment.confidence,
                selected_strategy=next_policy.strategy_name,
                gamma_base=next_policy.config.gamma_base,
                toxicity_spread_coeff=next_policy.config.toxicity_spread_coeff,
                vpin_defensive_threshold=next_policy.config.vpin_defensive_threshold,
                vpin_halt_threshold=next_policy.config.vpin_halt_threshold,
                base_order_qty=next_policy.config.base_order_qty,
                max_inventory=next_policy.config.max_inventory,
                max_drawdown_ticks=next_policy.config.max_drawdown_ticks,
                risk_halt_override=next_policy.risk_halt_override,
                risk_approved=verdict.approved,
                rollback_triggered=False,
                fallback_used=False,
                policy_version=next_version,
            )
            return telemetry, next_policy, tape, evaluation
        except Exception as exc:
            logger.warning("Supervisory inference failed; retaining safe fallback config (%s)", exc)
            fallback_used = True
            next_version = current_policy.policy_version + 1
            fallback_policy = ActivePolicy(strategy_name="adversarial_mm", config=self.base_config, policy_version=next_version)
            tape = PolicyTapeEntry(
                step=telemetry.end_step,
                window_index=telemetry.window_index,
                telemetry_hash=telemetry.telemetry_hash(),
                regime="fallback",
                confidence=0.0,
                selected_strategy=fallback_policy.strategy_name,
                gamma_base=fallback_policy.config.gamma_base,
                toxicity_spread_coeff=fallback_policy.config.toxicity_spread_coeff,
                vpin_defensive_threshold=fallback_policy.config.vpin_defensive_threshold,
                vpin_halt_threshold=fallback_policy.config.vpin_halt_threshold,
                base_order_qty=fallback_policy.config.base_order_qty,
                max_inventory=fallback_policy.config.max_inventory,
                max_drawdown_ticks=fallback_policy.config.max_drawdown_ticks,
                risk_halt_override=fallback_policy.risk_halt_override,
                risk_approved=True,
                rollback_triggered=False,
                fallback_used=fallback_used,
                policy_version=next_version,
            )
            return telemetry, fallback_policy, tape, evaluation

    def _apply_replay_entry(self, entry: PolicyTapeEntry) -> None:
        cfg = replace(
            self.base_config,
            gamma_base=entry.gamma_base,
            toxicity_spread_coeff=entry.toxicity_spread_coeff,
            vpin_defensive_threshold=entry.vpin_defensive_threshold,
            vpin_halt_threshold=entry.vpin_halt_threshold,
            base_order_qty=entry.base_order_qty,
            max_inventory=entry.max_inventory,
            max_drawdown_ticks=entry.max_drawdown_ticks,
        )
        with self._lock:
            prev_strat = self._active_policy.strategy_name
            if entry.selected_strategy != prev_strat:
                self.strategy_switches += 1
            if entry.fallback_used:
                self.fallback_count += 1
            if not entry.risk_approved:
                self.veto_count += 1
            if entry.rollback_triggered:
                self.rollback_count += 1
            self._regime_counts[entry.regime] = self._regime_counts.get(entry.regime, 0) + 1
            self._local_guard.config = cfg
            self._active_policy = ActivePolicy(
                strategy_name=entry.selected_strategy,
                config=cfg,
                risk_halt_override=entry.risk_halt_override,
                policy_version=entry.policy_version,
            )
            self._policy_tape.append(entry)


AgenticMarketMaker = HybridAgenticMarketMaker


def default_regime_switch_schedule(steps_per_phase: int = 400) -> tuple[RegimeConfig, ...]:
    """Four-phase dynamic regime transition: benign -> flash_crash -> spoofing -> toxic_informed."""
    return (
        replace(PRESET_REGIMES["benign"], steps=steps_per_phase),
        replace(PRESET_REGIMES["flash_crash"], steps=steps_per_phase),
        replace(PRESET_REGIMES["spoofing"], steps=steps_per_phase),
        replace(PRESET_REGIMES["toxic_informed"], steps=steps_per_phase),
    )


def _run_schedule_benchmark(
    schedule: tuple[RegimeConfig, ...],
    episodes: int,
    base_seed: int,
) -> dict[str, dict[str, float]]:
    """Evaluate HybridAgenticMarketMaker vs static baselines on a multi-phase regime schedule."""
    from amm.strategy import AvellanedaStoikovBaseline, NaiveSymmetricMarketMaker

    agg: dict[str, dict[str, list[float]]] = {}
    for ep in range(episodes):
        seed = base_seed + ep * 37
        hybrid = HybridAgenticMarketMaker(AgentConfig(agent_id="hybrid_agentic_mm"), review_interval=100)
        strats = [
            hybrid,
            AdversarialMarketMaker(AgentConfig(agent_id="adversarial_mm")),
            AvellanedaStoikovBaseline(AgentConfig(agent_id="pure_as_mm")),
            NaiveSymmetricMarketMaker(agent_id="naive_mm"),
        ]
        res = run_regime_switching_episode(strats, schedule=schedule, seed=seed)
        for aid, rec in res.items():
            bucket = agg.setdefault(aid, {"pnl": [], "sharpe": [], "dd": [], "viol": []})
            bucket["pnl"].append(float(rec["pnl_ticks"]))
            bucket["sharpe"].append(float(rec["step_sharpe"]))
            bucket["dd"].append(float(rec["max_drawdown_ticks"]))
            bucket["viol"].append(float(rec["invariant_violations"]))

    summary: dict[str, dict[str, float]] = {}
    for aid, b in agg.items():
        n = float(len(b["pnl"]))
        summary[aid] = {
            "mean_pnl_ticks": sum(b["pnl"]) / n,
            "mean_step_sharpe": sum(b["sharpe"]) / n,
            "mean_max_drawdown_ticks": sum(b["dd"]) / n,
            "total_invariant_violations": sum(b["viol"]),
        }
    return summary


def run_hybrid_regime_switch_benchmark(episodes: int = 4, base_seed: int = 2000) -> dict[str, dict[str, float]]:
    """Compare HybridAgenticMarketMaker vs baselines on the 4-phase dynamic regime schedule."""
    return _run_schedule_benchmark(default_regime_switch_schedule(steps_per_phase=400), episodes, base_seed)


def run_hybrid_oos_benchmark(episodes: int = 4, base_seed: int = 3000) -> dict[str, dict[str, float]]:
    """Compare HybridAgenticMarketMaker vs baselines across unseen randomized OOS regime shifts."""
    oos_schedule = (
        make_out_of_sample_regime(seed=base_seed + 50, steps=400),
        make_out_of_sample_regime(seed=base_seed + 51, steps=400),
        make_out_of_sample_regime(seed=base_seed + 52, steps=400),
    )
    return _run_schedule_benchmark(oos_schedule, episodes, base_seed)


if __name__ == "__main__":
    preset_summary = run_hybrid_regime_switch_benchmark()
    print("=== Hybrid Agentic vs Static Strategies (Dynamic 4-Phase Regime Schedule) ===")
    for aid, metrics in preset_summary.items():
        print(
            f"{aid:<20} | MeanPnL={metrics['mean_pnl_ticks']:+8.1f} | "
            f"StepSharpe={metrics['mean_step_sharpe']:6.2f} | "
            f"MaxDD={metrics['mean_max_drawdown_ticks']:6.1f} | "
            f"InvViol={int(metrics['total_invariant_violations'])}"
        )

    oos_summary = run_hybrid_oos_benchmark()
    print("\n=== Hybrid Agentic vs Static Strategies (3-Phase Out-of-Sample Stress Schedule) ===")
    for aid, metrics in oos_summary.items():
        print(
            f"{aid:<20} | MeanPnL={metrics['mean_pnl_ticks']:+8.1f} | "
            f"StepSharpe={metrics['mean_step_sharpe']:6.2f} | "
            f"MaxDD={metrics['mean_max_drawdown_ticks']:6.1f} | "
            f"InvViol={int(metrics['total_invariant_violations'])}"
        )
