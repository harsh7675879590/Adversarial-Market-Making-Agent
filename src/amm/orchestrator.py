"""Central 7-phase Agent Orchestrator for the Hybrid Agentic Market-Making System.

Enforces the explicit deterministic workflow:
  Observe -> Analyze -> Decide -> Validate -> Apply -> Evaluate -> Learn
while resolving conflicting agent recommendations, tracking per-regime strategy
performance, logging structured decisions, and honoring hard RiskGuard authority.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import logging
import math
import time
from typing import Any, Callable

from amm.types import AgentConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RegimeStats:
    """Running execution summary for a single (regime, strategy) pair."""

    windows: int = 0
    total_pnl_ticks: float = 0.0
    max_drawdown_ticks: float = 0.0
    adverse_markout_sum: float = 0.0

    @property
    def mean_pnl_ticks(self) -> float:
        return self.total_pnl_ticks / self.windows if self.windows > 0 else 0.0

    @property
    def mean_adverse_markout(self) -> float:
        return self.adverse_markout_sum / self.windows if self.windows > 0 else 0.0


class RegimePerformanceTracker:
    """Tracks per-regime strategy performance without mutating core execution state."""

    def __init__(self) -> None:
        self._stats: dict[tuple[str, str], RegimeStats] = {}

    def record(self, regime: str, strategy_name: str, window_pnl: float, drawdown: float, markout: float) -> None:
        key = (regime, strategy_name)
        prev = self._stats.get(key, RegimeStats())
        self._stats[key] = RegimeStats(
            windows=prev.windows + 1,
            total_pnl_ticks=prev.total_pnl_ticks + window_pnl,
            max_drawdown_ticks=max(prev.max_drawdown_ticks, drawdown),
            adverse_markout_sum=prev.adverse_markout_sum + markout,
        )

    def summary_for_regime(self, regime: str) -> dict[str, dict[str, float | int]]:
        out: dict[str, dict[str, float | int]] = {}
        for (reg, strat), st in self._stats.items():
            if reg == regime:
                out[strat] = {
                    "windows": st.windows,
                    "mean_pnl_ticks": round(st.mean_pnl_ticks, 2),
                    "max_drawdown_ticks": round(st.max_drawdown_ticks, 2),
                    "mean_adverse_markout": round(st.mean_adverse_markout, 3),
                }
        return out

    def snapshot(self) -> dict[str, dict[str, float | int]]:
        return {
            f"{reg}:{strat}": {
                "windows": st.windows,
                "total_pnl_ticks": round(st.total_pnl_ticks, 2),
                "mean_pnl_ticks": round(st.mean_pnl_ticks, 2),
                "max_drawdown_ticks": round(st.max_drawdown_ticks, 2),
                "mean_adverse_markout": round(st.mean_adverse_markout, 3),
            }
            for (reg, strat), st in sorted(self._stats.items())
        }


@dataclass(frozen=True, slots=True)
class AgentDecisionLogEntry:
    """Complete structured audit entry for one supervisory orchestration cycle."""

    step: int
    window_index: int
    telemetry_hash: str
    observed_vpin: float
    observed_sigma_ticks: float
    observed_drawdown_ticks: float
    observed_inventory: int
    observed_window_pnl: float
    analyst_regime: str
    analyst_confidence: float
    analyst_evidence: dict[str, float]
    proposed_strategy: str
    applied_strategy: str
    proposed_params: dict[str, float | int]
    applied_params: dict[str, float | int]
    risk_approved: bool
    risk_force_halt: bool
    risk_veto_reason: str | None
    conflict_resolution: str | None
    accepted: bool
    rejection_reason: str | None
    rollback_triggered: bool
    fallback_used: bool
    orchestration_ms: float
    policy_version: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_agent_conflicts(
    *,
    assessment: Any,
    proposed_strategy: str,
    current_strategy: str,
    proposal: Any,
    verdict: Any,
    base_config: AgentConfig,
) -> tuple[str, Any, str | None]:
    """Resolve conflicting directives across Strategy, AdaptiveParameter, and Risk agents.

    Priority order:
      1. RiskSupervisorAgent halt / veto overrides strategy & aggressive parameter shifts.
      2. High-confidence toxic/flash regimes disallow unprotected naive/pure-AS quoting.
      3. Parameter order sizes cannot exceed a safe fraction of tightened inventory cap.
    """
    conflict_notes: list[str] = []
    final_strategy = proposed_strategy
    final_proposal = proposal

    if verdict.force_halt or not verdict.approved:
        if proposed_strategy != current_strategy:
            final_strategy = current_strategy
            conflict_notes.append("risk_veto_held_strategy_switch")
    elif assessment.regime in ("flash_crash", "toxic_informed") and assessment.confidence >= 0.70:
        if proposed_strategy in ("naive_mm", "pure_as_mm"):
            final_strategy = "defensive_wide_mm" if assessment.regime == "flash_crash" else "adversarial_mm"
            conflict_notes.append(f"blocked_{proposed_strategy}_during_{assessment.regime}")

    safe_qty_ceiling = max(1, min(base_config.max_order_qty, verdict.max_inventory_cap))
    if final_proposal.base_order_qty > safe_qty_ceiling:
        final_proposal = replace(final_proposal, base_order_qty=safe_qty_ceiling)
        conflict_notes.append("clamped_qty_to_tightened_inv_cap")

    return final_strategy, final_proposal, ("; ".join(conflict_notes) if conflict_notes else None)


class AgentOrchestrator:
    """Explicit 7-phase coordinator: Observe -> Analyze -> Decide -> Validate -> Apply -> Evaluate -> Learn."""

    def __init__(
        self,
        *,
        base_config: AgentConfig,
        envelope: Any,
        analyst: Any,
        selector: Any,
        param_agent: Any,
        risk_supervisor: Any,
        perf_agent: Any,
        shadow_validate: bool = False,
        shadow_validator: Callable[[AgentConfig], bool] | None = None,
        supervisory_timeout_ms: float = 15_000.0,
        freeze_learning: bool = False,
        learner_hook: Callable[[Any, str, str, Any], None] | None = None,
        make_active_policy: Callable[..., Any],
        make_tape_entry: Callable[..., Any],
    ) -> None:
        self.base_config = base_config
        self.envelope = envelope
        self.analyst = analyst
        self.selector = selector
        self.param_agent = param_agent
        self.risk_supervisor = risk_supervisor
        self.perf_agent = perf_agent
        self.shadow_validate = shadow_validate
        self._shadow_validator = shadow_validator
        self.supervisory_timeout_ms = supervisory_timeout_ms
        self.freeze_learning = freeze_learning
        self.learner_hook = learner_hook
        self._make_active_policy = make_active_policy
        self._make_tape_entry = make_tape_entry

        self.regime_tracker = RegimePerformanceTracker()
        self.decision_log: list[AgentDecisionLogEntry] = []
        self._last_window_context: tuple[Any, str, str] | None = None

    def reset(self) -> None:
        self.regime_tracker = RegimePerformanceTracker()
        self.decision_log.clear()
        self._last_window_context = None

    def run_cycle(
        self,
        *,
        telemetry: Any,
        current_policy: Any,
        pnl_history: list[float],
        promotion_dd_baseline: float | None,
        windows_since_switch: int,
    ) -> tuple[Any, Any, Any, Any, AgentDecisionLogEntry]:
        """Execute Observe -> Analyze -> Decide -> Validate -> Apply -> Evaluate -> Learn."""
        t0 = time.perf_counter()

        # 1. OBSERVE (telemetry already summarized from market & ledger streams)
        prev_ctx = self._last_window_context

        # 6/Pre-check EVALUATE rolling performance for post-promotion rollback before new changes.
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

        # 7. LEARN from realized previous window -> outcome under previous (regime, strategy).
        if prev_ctx is not None:
            prev_tel, prev_regime, prev_strat = prev_ctx
            self.regime_tracker.record(
                regime=prev_regime,
                strategy_name=prev_strat,
                window_pnl=telemetry.window_pnl_ticks,
                drawdown=telemetry.drawdown_ticks,
                markout=telemetry.mean_adverse_markout,
            )
            if not self.freeze_learning and self.learner_hook is not None:
                try:
                    self.learner_hook(prev_tel, prev_regime, prev_strat, telemetry)
                except Exception as exc:
                    logger.warning("Learner hook raised error (ignored safely): %s", exc)

        if evaluation.rollback_triggered:
            next_ver = current_policy.policy_version + 1
            rolled = self._make_active_policy(
                strategy_name="adversarial_mm",
                config=self.base_config,
                risk_halt_override=False,
                policy_version=next_ver,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            tape = self._build_tape_entry(telemetry, "rollback", 1.0, rolled, True, True, False, next_ver)
            log_entry = self._build_log_entry(
                telemetry=telemetry,
                regime="rollback",
                confidence=1.0,
                evidence={"drawdown_ticks": round(telemetry.drawdown_ticks, 2), "adverse_markout": round(telemetry.mean_adverse_markout, 3)},
                proposed_strategy="adversarial_mm",
                applied_policy=rolled,
                proposed_params=self._cfg_dict(self.base_config),
                risk_approved=True,
                risk_force_halt=False,
                risk_veto_reason=None,
                conflict_resolution="auto_rollback_to_baseline",
                accepted=True,
                rejection_reason=None,
                rollback_triggered=True,
                fallback_used=False,
                elapsed_ms=elapsed_ms,
                policy_version=next_ver,
            )
            self._last_window_context = (telemetry, "rollback", rolled.strategy_name)
            return telemetry, rolled, tape, evaluation, log_entry

        try:
            # 2. ANALYZE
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
            evidence = {
                "mean_vpin": round(telemetry.mean_vpin, 4),
                "max_vpin": round(telemetry.max_vpin, 4),
                "mean_sigma": round(telemetry.mean_sigma_ticks, 4),
                "mean_abs_ofi": round(telemetry.mean_abs_ofi, 4),
                "adverse_markout": round(telemetry.mean_adverse_markout, 4),
                "toxicity_score": round(assessment.toxicity_score, 4),
            }

            # 3. DECIDE (Strategy + Adaptive Parameters + Risk Supervisor + Conflict Resolution)
            regime_perf = self.regime_tracker.summary_for_regime(assessment.regime)
            selection = self.selector.select(
                telemetry,
                assessment,
                current_policy.strategy_name,
                windows_since_switch,
                self.envelope,
                regime_perf=regime_perf,
                explore=not self.freeze_learning,
            )
            proposal = self.param_agent.propose(
                telemetry, assessment, current_policy.config, self.base_config, self.envelope
            )
            verdict = self.risk_supervisor.review(
                telemetry, assessment, proposal, self.base_config, self.envelope
            )

            resolved_strat, resolved_prop, conflict_note = resolve_agent_conflicts(
                assessment=assessment,
                proposed_strategy=selection.strategy_name,
                current_strategy=current_policy.strategy_name,
                proposal=proposal,
                verdict=verdict,
                base_config=self.base_config,
            )

            # 4. VALIDATE (Timeout check + Parameter/Risk Envelope + Optional Shadow Gate)
            if (time.perf_counter() - t0) * 1000.0 > self.supervisory_timeout_ms:
                raise TimeoutError("Supervisory cycle exceeded timeout budget")

            candidate_cfg = replace(
                self.base_config,
                gamma_base=resolved_prop.gamma_base,
                toxicity_spread_coeff=resolved_prop.toxicity_spread_coeff,
                vpin_defensive_threshold=resolved_prop.vpin_defensive_threshold,
                vpin_halt_threshold=resolved_prop.vpin_halt_threshold,
                base_order_qty=resolved_prop.base_order_qty,
                max_inventory=verdict.max_inventory_cap,
                max_drawdown_ticks=verdict.max_drawdown_cap,
            )
            self._validate_candidate_config(candidate_cfg)

            accepted = True
            rejection_reason: str | None = None
            if self.shadow_validate and self._shadow_validator is not None:
                if not self._shadow_validator(candidate_cfg):
                    accepted = False
                    rejection_reason = "shadow_validation_gate_rejected"

            # 5. APPLY
            next_ver = current_policy.policy_version + 1
            if not verdict.approved or not accepted:
                next_policy = self._make_active_policy(
                    strategy_name=current_policy.strategy_name,
                    config=replace(
                        current_policy.config,
                        max_inventory=verdict.max_inventory_cap,
                        max_drawdown_ticks=verdict.max_drawdown_cap,
                    ),
                    risk_halt_override=verdict.force_halt,
                    policy_version=next_ver,
                )
                if not verdict.approved and rejection_reason is None:
                    rejection_reason = verdict.veto_reason or "risk_supervisor_veto"
            else:
                next_policy = self._make_active_policy(
                    strategy_name=resolved_strat,
                    config=candidate_cfg,
                    risk_halt_override=verdict.force_halt,
                    policy_version=next_ver,
                )

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            tape = self._build_tape_entry(
                telemetry,
                assessment.regime,
                assessment.confidence,
                next_policy,
                verdict.approved,
                False,
                not accepted,
                next_ver,
            )
            log_entry = self._build_log_entry(
                telemetry=telemetry,
                regime=assessment.regime,
                confidence=assessment.confidence,
                evidence=evidence,
                proposed_strategy=selection.strategy_name,
                applied_policy=next_policy,
                proposed_params=self._cfg_dict_from_prop(proposal),
                risk_approved=verdict.approved,
                risk_force_halt=verdict.force_halt,
                risk_veto_reason=verdict.veto_reason,
                conflict_resolution=conflict_note,
                accepted=verdict.approved and accepted,
                rejection_reason=rejection_reason,
                rollback_triggered=False,
                fallback_used=not accepted,
                elapsed_ms=elapsed_ms,
                policy_version=next_ver,
            )
            self._last_window_context = (telemetry, assessment.regime, next_policy.strategy_name)
            return telemetry, next_policy, tape, evaluation, log_entry

        except Exception as exc:
            logger.warning("Supervisory orchestration failed; keeping safe fallback (%s)", exc)
            next_ver = current_policy.policy_version + 1
            fallback_policy = self._make_active_policy(
                strategy_name="adversarial_mm",
                config=self.base_config,
                risk_halt_override=False,
                policy_version=next_ver,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            tape = self._build_tape_entry(telemetry, "fallback", 0.0, fallback_policy, True, False, True, next_ver)
            log_entry = self._build_log_entry(
                telemetry=telemetry,
                regime="fallback",
                confidence=0.0,
                evidence={"mean_vpin": round(telemetry.mean_vpin, 4), "mean_sigma": round(telemetry.mean_sigma_ticks, 4)},
                proposed_strategy=current_policy.strategy_name,
                applied_policy=fallback_policy,
                proposed_params=self._cfg_dict(current_policy.config),
                risk_approved=True,
                risk_force_halt=False,
                risk_veto_reason=None,
                conflict_resolution="exception_fallback",
                accepted=False,
                rejection_reason=type(exc).__name__,
                rollback_triggered=False,
                fallback_used=True,
                elapsed_ms=elapsed_ms,
                policy_version=next_ver,
            )
            self._last_window_context = (telemetry, "fallback", fallback_policy.strategy_name)
            return telemetry, fallback_policy, tape, evaluation, log_entry

    def _validate_candidate_config(self, cfg: AgentConfig) -> None:
        env = self.envelope
        if not (env.gamma_range[0] <= cfg.gamma_base <= env.gamma_range[1]):
            raise ValueError("gamma_base outside PolicyEnvelope")
        if not (env.tox_coeff_range[0] <= cfg.toxicity_spread_coeff <= env.tox_coeff_range[1]):
            raise ValueError("toxicity_spread_coeff outside PolicyEnvelope")
        if not (env.vpin_def_range[0] <= cfg.vpin_defensive_threshold <= env.vpin_def_range[1]):
            raise ValueError("vpin_defensive_threshold outside PolicyEnvelope")
        if not (env.vpin_halt_range[0] <= cfg.vpin_halt_threshold <= env.vpin_halt_range[1]):
            raise ValueError("vpin_halt_threshold outside PolicyEnvelope")
        if not (env.base_qty_range[0] <= cfg.base_order_qty <= env.base_qty_range[1]):
            raise ValueError("base_order_qty outside PolicyEnvelope")
        if env.tighten_only_risk and (
            cfg.max_inventory > self.base_config.max_inventory
            or cfg.max_drawdown_ticks > self.base_config.max_drawdown_ticks
        ):
            raise ValueError("Candidate violated tighten-only risk bounds")

    def _build_tape_entry(
        self,
        telemetry: Any,
        regime: str,
        confidence: float,
        policy: Any,
        risk_approved: bool,
        rollback_triggered: bool,
        fallback_used: bool,
        policy_version: int,
    ) -> Any:
        return self._make_tape_entry(
            step=telemetry.end_step,
            window_index=telemetry.window_index,
            telemetry_hash=telemetry.telemetry_hash(),
            regime=regime,
            confidence=confidence,
            selected_strategy=policy.strategy_name,
            gamma_base=policy.config.gamma_base,
            toxicity_spread_coeff=policy.config.toxicity_spread_coeff,
            vpin_defensive_threshold=policy.config.vpin_defensive_threshold,
            vpin_halt_threshold=policy.config.vpin_halt_threshold,
            base_order_qty=policy.config.base_order_qty,
            max_inventory=policy.config.max_inventory,
            max_drawdown_ticks=policy.config.max_drawdown_ticks,
            risk_halt_override=policy.risk_halt_override,
            risk_approved=risk_approved,
            rollback_triggered=rollback_triggered,
            fallback_used=fallback_used,
            policy_version=policy_version,
        )

    @staticmethod
    def _cfg_dict(cfg: AgentConfig) -> dict[str, float | int]:
        return {
            "gamma_base": round(cfg.gamma_base, 4),
            "toxicity_spread_coeff": round(cfg.toxicity_spread_coeff, 2),
            "vpin_defensive_threshold": round(cfg.vpin_defensive_threshold, 4),
            "vpin_halt_threshold": round(cfg.vpin_halt_threshold, 4),
            "base_order_qty": cfg.base_order_qty,
            "max_inventory": cfg.max_inventory,
            "max_drawdown_ticks": round(cfg.max_drawdown_ticks, 2),
        }

    @staticmethod
    def _cfg_dict_from_prop(prop: Any) -> dict[str, float | int]:
        return {
            "gamma_base": round(prop.gamma_base, 4),
            "toxicity_spread_coeff": round(prop.toxicity_spread_coeff, 2),
            "vpin_defensive_threshold": round(prop.vpin_defensive_threshold, 4),
            "vpin_halt_threshold": round(prop.vpin_halt_threshold, 4),
            "base_order_qty": prop.base_order_qty,
        }

    def _build_log_entry(
        self,
        *,
        telemetry: Any,
        regime: str,
        confidence: float,
        evidence: dict[str, float],
        proposed_strategy: str,
        applied_policy: Any,
        proposed_params: dict[str, float | int],
        risk_approved: bool,
        risk_force_halt: bool,
        risk_veto_reason: str | None,
        conflict_resolution: str | None,
        accepted: bool,
        rejection_reason: str | None,
        rollback_triggered: bool,
        fallback_used: bool,
        elapsed_ms: float,
        policy_version: int,
    ) -> AgentDecisionLogEntry:
        return AgentDecisionLogEntry(
            step=telemetry.end_step,
            window_index=telemetry.window_index,
            telemetry_hash=telemetry.telemetry_hash(),
            observed_vpin=round(telemetry.mean_vpin, 4),
            observed_sigma_ticks=round(telemetry.mean_sigma_ticks, 4),
            observed_drawdown_ticks=round(telemetry.drawdown_ticks, 2),
            observed_inventory=telemetry.end_inventory,
            observed_window_pnl=round(telemetry.window_pnl_ticks, 2),
            analyst_regime=regime,
            analyst_confidence=round(confidence, 4),
            analyst_evidence=evidence,
            proposed_strategy=proposed_strategy,
            applied_strategy=applied_policy.strategy_name,
            proposed_params=proposed_params,
            applied_params=self._cfg_dict(applied_policy.config),
            risk_approved=risk_approved,
            risk_force_halt=risk_force_halt,
            risk_veto_reason=risk_veto_reason,
            conflict_resolution=conflict_resolution,
            accepted=accepted,
            rejection_reason=rejection_reason,
            rollback_triggered=rollback_triggered,
            fallback_used=fallback_used,
            orchestration_ms=round(elapsed_ms, 4),
            policy_version=policy_version,
        )
