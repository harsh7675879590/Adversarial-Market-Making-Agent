# Hybrid Agentic Architecture

## 1. Design Principle: Dual-Clock Deterministic Isolation
To preserve sub-millisecond deterministic market-making execution while adding adaptive multi-agent supervision, the system separates **Fast Execution** from **Supervisory Intelligence**:

```mermaid
flowchart LR
    LOB["LimitOrderBook + AdversarialFlowEngine"] -->|"L2Snapshot / Tape / Fills"| FAST["Fast Quoting Core (ToxicityEstimator + Active Kernel)"]
    FAST -->|"QuoteIntent"| LOCAL_RG["Local Tighten-Only RiskGuard"]
    LOCAL_RG -->|"QuoteIntent"| EXT_RG["Outer Hard RiskGuard (Final Authority)"]
    EXT_RG -->|"Sanitized Orders"| LOB

    FAST -->|"Every W Steps: WindowTelemetry (Numeric Only)"| ORCH["AgentOrchestrator: Observe->Analyze->Decide->Validate->Apply->Evaluate->Learn"]
    ORCH --> A1["1. MarketAnalystAgent"]
    ORCH --> A2["2. StrategySelectionAgent (Rule / Bandit / Reasoner)"]
    ORCH --> A3["3. AdaptiveParameterAgent"]
    ORCH --> A4["4. RiskSupervisorAgent (Tighten-Only)"]
    ORCH --> A5["5. PerformanceEvaluationAgent (Rollback)"]
    A1 & A2 & A3 & A4 & A5 --> GATE["Conflict Resolution + PolicyEnvelope + Shadow Gate"]
    GATE -->|"Atomic ActivePolicy + PolicyTape"| FAST
```

**Core Safety Rule:** No LLM, bandit, or supervisory agent executes directly in the order hot path (`on_step`) or can bypass/weaken `RiskGuard`. When async or external reasoners lag, fail, or return malformed outputs, quoting continues safely with baseline deterministic parameters.

---

## 2. Five Specialized Supervisory Agents ([src/amm/hybrid.py](src/amm/hybrid.py))

1. **Market Analyst Agent (`MarketAnalystAgent`)**
   - **Inputs:** Windowed numeric `WindowTelemetry` (`mean_vpin`, `max_vpin`, `mean_sigma_ticks`, `mean_abs_ofi`, `mean_adverse_markout`, `mean_c2t`, `mean_spread_ticks`, `drawdown_ticks`, `fills_count`).
   - **Output:** `RegimeAssessment(regime, confidence, toxicity_score, rationale)` classifying `benign`, `toxic_informed`, `flash_crash`, or `spoofing` using thresholds empirically calibrated on `TUNE_SEEDS (0..5)`.

2. **Strategy Selection Agent (`StrategySelectionAgent`)**
   - **Integrated Strategies (`ALLOWED_STRATEGIES`):**
     - `adversarial_mm` ([AdversarialMarketMaker](src/amm/strategy.py))
     - `defensive_wide_mm` (toxicity-amplified conservative quoting kernel)
     - `pure_as_mm` ([AvellanedaStoikovBaseline](src/amm/strategy.py))
     - `naive_mm` ([NaiveSymmetricMarketMaker](src/amm/strategy.py))
   - **Controls:** Hysteresis cooldown (`strategy_cooldown_windows`), minimum switch confidence (`min_switch_confidence = 0.60`), per-regime realized statistics (`RegimePerformanceTracker`), and optional LinUCB Contextual Bandit (`bandit`) or `RoleReasoner`.

3. **Risk Supervisor Agent (`RiskSupervisorAgent`)**
   - **Privileges:** Strictly **tighten-only** (`tighten_only_risk = True`). May force a quoting halt (`force_halt=True`) or lower `max_inventory_cap` / `max_drawdown_cap`, but cannot raise ceilings past `base_config`. Enforced immediately via `_local_guard` in `HybridAgenticMarketMaker.on_step()`.

4. **Adaptive Parameter Agent (`AdaptiveParameterAgent`)**
   - **Controlled Parameters:** `gamma_base`, `toxicity_spread_coeff`, `vpin_defensive_threshold`, `vpin_halt_threshold`, `base_order_qty`.
   - **Safeguards:** Hard bounds in `PolicyEnvelope`, per-update relative delta limit (`max_rel_step_delta = 0.25`), `vpin_def < vpin_halt - 0.04`, and optional deterministic shadow simulation gate (`_shadow_validate_config`).

5. **Performance Evaluation Agent (`PerformanceEvaluationAgent`)**
   - Monitors rolling window Sharpe proxy, drawdown expansion after non-baseline promotion (`rollback_drawdown_delta_ticks = 140.0`), and adverse markout (`rollback_markout_floor_ticks = -1.25`). Automatically triggers baseline rollback (`adversarial_mm`, `base_config`) on degradation.

---

## 3. Central 7-Stage Orchestrator ([src/amm/orchestrator.py](src/amm/orchestrator.py))
`AgentOrchestrator.run_cycle(...)` enforces:
1. **Observe** — Snapshot numeric `WindowTelemetry` without untrusted exchange strings.
2. **Analyze** — Classify regime & attach quantitative evidence dictionary.
3. **Decide** — Consult Performance, Strategy Selector, Adaptive Parameter, and Risk Supervisor agents, then run `resolve_agent_conflicts(...)`:
   - Risk vetoes/halts block strategy switches.
   - High-confidence `flash_crash` or `toxic_informed` regimes block unprotected `naive_mm` / `pure_as_mm`.
   - Order quantities clamp below tightened inventory limits.
4. **Validate** — Enforce `supervisory_timeout_ms`, `PolicyEnvelope` range checks, tighten-only risk bounds, and optional shadow simulation probe.
5. **Apply** — Emit immutable `ActivePolicy`, `PolicyTapeEntry` (deterministic replay tape), and `AgentDecisionLogEntry`.
6. **Evaluate** — Record rolling window outcome & rollback triggers.
7. **Learn** — Update `RegimePerformanceTracker` and (only when `freeze_learning=False`) invoke the LinUCB `learner_hook`.

---

## 4. Optional External LLM Adapter ([src/amm/llm_reasoner.py](src/amm/llm_reasoner.py))
- Standard-library HTTP/JSON connector supporting both OpenAI-compatible and Google Gemini (`?key=` + `thinkingConfig: {thinkingBudget: 0}`) endpoints.
- Includes `BatchedLLMSupervisor` (all 4 roles in 1 JSON request per window), numeric-only prompts, strict JSON extraction, redacted config repr, suppressed traceback URL chaining, and automatic fallback to deterministic baseline quoting on timeout or HTTP error.
