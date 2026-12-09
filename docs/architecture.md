# System Architecture & Control Flow

## 1. Dual-Clock Design Principle

To preserve deterministic, sub-millisecond quoting while supporting adaptive supervisory control, the engine isolates **Fast Tick Execution** from **Windowed Supervisory Intelligence**:

```mermaid
flowchart LR
    LOB["LimitOrderBook (FIFO, STP, Integer Ticks)"] -->|"L2Snapshot + Tape + Fills + C2T"| FAST["Fast Quoting Kernel (ToxicityEstimator + Active Policy)"]
    FAST -->|"QuoteIntent"| LOCAL_RG["Local Tighten-Only RiskGuard"]
    LOCAL_RG -->|"QuoteIntent"| EXT_RG["Outer Hard RiskGuard (Final Authority)"]
    EXT_RG -->|"Sanitized Post-Only Orders"| LOB
    FLOW["AdversarialFlowEngine (Noise, Informed, Cascade, Spoofer)"] -->|"Market & Limit Flow"| LOB

    FAST -->|"Every W Steps: WindowTelemetry (Numeric Only)"| ORCH["AgentOrchestrator: Observe -> Analyze -> Decide -> Validate -> Apply -> Evaluate -> Learn"]
    ORCH --> A1["1. MarketAnalystAgent"]
    ORCH --> A2["2. StrategySelectionAgent (Rule / LinUCB / Reasoner)"]
    ORCH --> A3["3. AdaptiveParameterAgent"]
    ORCH --> A4["4. RiskSupervisorAgent (Tighten-Only)"]
    ORCH --> A5["5. PerformanceEvaluationAgent (Auto-Rollback)"]
    A1 & A2 & A3 & A4 & A5 --> GATE["Conflict Resolution + PolicyEnvelope + Shadow Gate"]
    GATE -->|"Immutable ActivePolicy + PolicyTapeEntry"| FAST
```

**Non-Negotiable Invariant:** Neither the LinUCB policy, parameter optimizer, nor any optional LLM adapter runs inside the latency-sensitive per-tick quote path (`on_step`) or can relax hard risk bounds enforced by `RiskGuard`.

---

## 2. Supervisory Execution Sequence

```mermaid
sequenceDiagram
    participant Env as LOB / Exchange Feed
    participant Fast as Fast Execution Plane
    participant RG as RiskGuard
    participant Orch as AgentOrchestrator

    loop Every Market Step (t)
        Env->>Fast: L2Snapshot + Trades + Fills + C2T
        Fast->>Fast: Update EWMA Vol, OFI, VPIN, Markout
        Fast->>RG: QuoteIntent (bid, ask, sizes)
        RG->>RG: Enforce ±Q_max, Resting Exposure, Post-Only, Collar, Drawdown Halt
        RG-->>Env: Sanitized Orders (or Pull-All)
    end

    Note over Fast,Orch: Every W Steps (Window Boundary)
    Fast->>Orch: Numeric WindowTelemetry
    Orch->>Orch: Analyze Regime & Resolve Multi-Agent Conflicts
    Orch->>Orch: Validate PolicyEnvelope & Shadow Gate
    alt Validated Within Timeout
        Orch-->>Fast: Atomic ActivePolicy + PolicyTapeEntry
    else Timeout / Validation Reject
        Orch-->>Fast: Retain Safe Baseline Policy (fallback_used=True)
    end
```

---

## 3. Core Quantitative Components

| Module | Responsibility | Key Invariants |
|---|---|---|
| `src/amm/types.py` | Domain configs & `MarketMakerStrategy` protocol | Integer ticks/lots; explicit `math.isfinite()` validation in `__post_init__` |
| `src/amm/lob.py` | Deterministic FIFO `LimitOrderBook` & `AgentLedger` | `O(1)` cancel via `OrderedDict`, cancel-resting STP, zero-sum cash & inventory |
| `src/amm/toxicity.py` | Microstructure signal estimator | EWMA volatility, L1+trade OFI, `O(1)` bucket VPIN bursts, bounded markout queue |
| `src/amm/strategy.py` | Quoting strategies (`AdversarialMarketMaker`, `AvellanedaStoikovBaseline`, `NaiveSymmetricMarketMaker`) | Closed-form Avellaneda–Stoikov skew, spoof dampening, directional spread widening |
| `src/amm/risk.py` | Independent pre-trade `RiskGuard` | Hard `±Q_max` cap, resting open-order headroom clamp, collars, sticky drawdown halt |
| `src/amm/adversaries.py` | Multi-agent adversarial flow & stress generators | Stationary regimes + 4-phase switching + `make_out_of_sample_regime` |
| `src/amm/simulator.py` | Tournament & evaluation runner | Strict seed isolation, `ddof=1` Sharpe & Student-t CI95, fill/maker attribution |

---

## 4. Five Supervisory Agents & Orchestrator

Implemented in [`src/amm/hybrid.py`](../src/amm/hybrid.py) and [`src/amm/orchestrator.py`](../src/amm/orchestrator.py):

1. **`MarketAnalystAgent`:** Consumes numeric `WindowTelemetry` (`mean_vpin`, `max_vpin`, `mean_sigma_ticks`, `mean_abs_ofi`, `mean_adverse_markout`, `mean_c2t`, `mean_spread_ticks`, `drawdown_ticks`, `fills_count`) and outputs `RegimeAssessment(regime, confidence, toxicity_score, rationale)`.
2. **`StrategySelectionAgent`:** Selects among `adversarial_mm`, `defensive_wide_mm`, `pure_as_mm`, and `naive_mm` with hysteresis cooldown (`strategy_cooldown_windows`), minimum switch confidence (`min_switch_confidence = 0.60`), per-regime realized tracking (`RegimePerformanceTracker`), and optional LinUCB contextual bandit or external reasoner.
3. **`AdaptiveParameterAgent`:** Proposes bounded updates to `gamma_base`, `toxicity_spread_coeff`, `vpin_defensive_threshold`, `vpin_halt_threshold`, and `base_order_qty` constrained by `PolicyEnvelope` ranges, `max_rel_step_delta = 0.25`, `vpin_def < vpin_halt - 0.04`, and optional deterministic shadow gating (`_shadow_validate_config`).
4. **`RiskSupervisorAgent`:** Strictly **tighten-only** (`tighten_only_risk = True`). May force a halt or tighten `max_inventory_cap` / `max_drawdown_cap`; enforced immediately via `_local_guard` in `HybridAgenticMarketMaker.on_step()`.
5. **`PerformanceEvaluationAgent`:** Tracks rolling Sharpe proxy, drawdown expansion after non-baseline promotion (`rollback_drawdown_delta_ticks = 140.0`), and adverse markout (`rollback_markout_floor_ticks = -1.25`), triggering automatic baseline rollback on degradation.

### Orchestrator Cycle (`AgentOrchestrator.run_cycle`)
1. **Observe:** Build sanitized numeric telemetry (no untrusted raw exchange strings).
2. **Analyze:** Run `MarketAnalystAgent` with live context.
3. **Decide:** Collect agent recommendations and resolve conflicts via `resolve_agent_conflicts(...)` (risk halts block switches; high-confidence stress blocks unprotected `naive_mm`/`pure_as_mm`; order sizes clamp below tightened inventory caps).
4. **Validate:** Enforce wall-clock `supervisory_timeout_ms`, `PolicyEnvelope`, tighten-only bounds, and optional shadow gate.
5. **Apply:** Emit immutable `ActivePolicy`, deterministic replay `PolicyTapeEntry`, and `AgentDecisionLogEntry`.
6. **Evaluate:** Update rolling performance & rollback checks.
7. **Learn:** Update `RegimePerformanceTracker` and (when `freeze_learning=False`) invoke the LinUCB trainer hook.

---

## 5. External Transport Boundary & Optional LLM Adapter

- **Live Adapter Boundary ([`src/amm/adapter.py`](../src/amm/adapter.py)):** `TournamentAdapter` defines `poll()` and `send_quotes(QuoteIntent)`. `AgentRunner` wraps thread-safe (`RLock`) execution, strict payload validation (NaN/inf/bool rejection, L1/L2 consistency, monotone timestamp checks), LRU fill deduplication (`OrderedDict`, capacity `20,000`), and fail-closed quote pulls on stale, malformed, or failing I/O.
- **Optional LLM Connector ([`src/amm/llm_reasoner.py`](../src/amm/llm_reasoner.py)):** Standard-library HTTP/JSON connector supporting OpenAI-compatible and Gemini endpoints (`BatchedLLMSupervisor`, 1 batched JSON call per window), numeric-only prompts, key redaction in repr/tracebacks, and automatic deterministic fallback on timeout or HTTP failure.
