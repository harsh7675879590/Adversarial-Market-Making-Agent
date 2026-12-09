<div align="center">

# Adversarial Market-Making Agent (Hybrid Agentic System)

**Quantitative Market-Making Engine · Dual-Clock Multi-Agent Supervision · Deterministic Risk Control**

<p>
  <img src="https://img.shields.io/badge/Domain-Quantitative_Finance-3157A4?style=flat-square" alt="Quantitative Finance" />
  <img src="https://img.shields.io/badge/Python-3.12.4-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12.4" />
  <img src="https://img.shields.io/badge/Dependencies-uv_locked-DE5FE9?style=flat-square" alt="uv locked" />
  <img src="https://img.shields.io/badge/Tests-52_Passing-15803D?style=flat-square" alt="52 Tests Passing" />
  <img src="https://img.shields.io/badge/Invariants-0_Violations-15803D?style=flat-square" alt="0 Invariant Violations" />
  <img src="https://img.shields.io/badge/Docker-Non--Root_Compose-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker Ready" />
  <img src="https://img.shields.io/badge/CI-GitHub_Actions-2088FF?style=flat-square&logo=github-actions&logoColor=white" alt="GitHub Actions CI" />
</p>

An end-to-end deterministic **Adversarial Market-Making Engine** and integer-tick **FIFO Limit Order Book** paired with a **Dual-Clock 5-Agent Supervisory System** and **Disjoint LinUCB Contextual Bandit**, maintaining hard pre-trade risk invariants while adapting cleanly across adversarial and regime-switching flows.

</div>

---

## Evaluation Dashboard Preview

Generated automatically by `amm-eval` (`reports/benchmark_report.html`), displaying core tournament telemetry, synchronized VPIN/inventory curves, 4-way baseline comparisons, LinUCB training convergence, and structured agent decision logs:

![Adversarial Market-Making Evaluation Dashboard](docs/assets/dashboard_preview.png)

---

## System Architecture & Execution Flow

The platform separates latency-critical **tick quoting** (`p50 ~70 us`) from slower **windowed supervisory intelligence** so adaptive decisions never block order placement or bypass hard risk enforcement:

### 1. Dual-Clock Hybrid Architecture

```mermaid
flowchart LR
    LOB["LimitOrderBook (FIFO, Cancel-Resting STP, Integer Ticks)"] -->|"L2Snapshot + Tape + Fills + C2T"| FAST["Fast Execution Plane (ToxicityEstimator + Active Kernel)"]
    FAST -->|"QuoteIntent"| LOCAL_RG["Local Tighten-Only RiskGuard"]
    LOCAL_RG -->|"QuoteIntent"| EXT_RG["Outer Hard RiskGuard (Final Pre-Trade Authority)"]
    EXT_RG -->|"Sanitized Post-Only Orders"| LOB
    FLOW["AdversarialFlowEngine (Noise, Informed Snipers, Cascade, Spoofer)"] -->|"Order Flow"| LOB

    FAST -->|"Every W Steps: WindowTelemetry (Numeric Only)"| ORCH["AgentOrchestrator (Observe -> Analyze -> Decide -> Validate -> Apply -> Evaluate -> Learn)"]
    ORCH --> A1["MarketAnalystAgent"]
    ORCH --> A2["StrategySelectionAgent (Rule / LinUCB / Reasoner)"]
    ORCH --> A3["AdaptiveParameterAgent"]
    ORCH --> A4["RiskSupervisorAgent"]
    ORCH --> A5["PerformanceEvaluationAgent"]
    A1 & A2 & A3 & A4 & A5 --> GATE["Conflict Resolution + PolicyEnvelope + Shadow Gate"]
    GATE -->|"Immutable ActivePolicy + PolicyTapeEntry"| FAST
```

### 2. Per-Tick & Supervisory Control Flow

```mermaid
flowchart TD
    T["Tick Input (TournamentAdapter.poll or LOB Step)"] --> VAL{"AgentRunner Feed Validation"}
    VAL -->|"Malformed / Stale / Crossed Book / Exception"| PULL["Fail-Closed: Cancel & Pull All Quotes"]
    VAL -->|"Valid ParsedFeedTick"| SIG["ToxicityEstimator: EWMA Vol, OFI, VPIN, Markout, C2T"]
    SIG --> KERNEL["Active Strategy Kernel (Adversarial / DefensiveWide / PureAS / Naive)"]
    KERNEL --> RG{"RiskGuard Pre-Trade Gate (±Q_max, Exposure, Collar, Drawdown Halt)"}
    RG -->|"Sanitized QuoteIntent"| SEND["Send Post-Only Orders"]
    SEND --> WIN{"Window Boundary (step % W == 0)?"}
    WIN -->|"No"| T
    WIN -->|"Yes"| SUP["7-Stage AgentOrchestrator Cycle"]
    SUP --> CHK{"Within Timeout & PolicyEnvelope & Tighten-Only Risk?"}
    CHK -->|"Approved"| SWAP["Atomic Policy Promotion + Decision Log"]
    CHK -->|"Rejected / Timeout"| FALLBACK["Retain Safe Baseline (fallback_used=True)"]
    SWAP & FALLBACK --> T
```

---

## Repository Structure & Modules

| Module / Directory | Responsibility | Key Guarantees |
|---|---|---|
| `src/amm/types.py` | Domain models & `MarketMakerStrategy` protocol | Integer ticks (`0.01`) & lots; explicit `math.isfinite()` bounds checking |
| `src/amm/lob.py` | FIFO `LimitOrderBook` & `AgentLedger` | `O(1)` cancel via `OrderedDict`; cancel-resting STP; zero-sum accounting |
| `src/amm/toxicity.py` | Microstructure toxicity estimator | EWMA volatility, L1+trade OFI, `O(1)` VPIN buckets, bounded markout queue |
| `src/amm/strategy.py` | Baseline & core quoting algorithms | `AdversarialMarketMaker`, `AvellanedaStoikovBaseline`, `NaiveSymmetricMarketMaker` |
| `src/amm/risk.py` | Independent pre-trade `RiskGuard` | `±Q_max` inventory cap, open-order headroom clamp, post-only, sticky DD halt |
| `src/amm/adversaries.py` | Adversarial market simulator & regime generator | Multi-phase `set_regime` switching & `make_out_of_sample_regime` |
| `src/amm/simulator.py` | Deterministic episode & tournament harness | Disjoint seed enforcement, exact `ddof=1` Sharpe, Student-t 95% CI |
| `src/amm/hybrid.py` & `src/amm/orchestrator.py` | 5 supervisory agents & 7-stage `AgentOrchestrator` | Dual-clock isolation, conflict resolution, tighten-only veto, auto-rollback |
| `src/amm/bandit.py` | Disjoint LinUCB contextual selector | Bounded 8-D features, non-finite rejection, safe JSON checkpoints & `.prev` rollback |
| `src/amm/llm_reasoner.py` | Optional OpenAI/Gemini REST adapter | Numeric-only prompts, single-call batching, key redaction, timeout fallback |
| `src/amm/adapter.py` & `src/amm/cli.py` | Exchange boundary (`AgentRunner`) & HTML dashboard | `RLock` thread safety, LRU fill dedup, strict feed coercion, atomic file writes |

*Deep-Dive Documentation:* [Architecture & Control Flow](docs/architecture.md) · [Training, OOS Evaluation & Benchmarks](docs/benchmarks.md)

---

## Empirical Performance Summary

All benchmarks enforce disjoint seeds: `TUNE_SEEDS (0..5)`, `TRAIN_SEEDS (100..107)`, `VAL_SEEDS (500..503)`, and untouched `EVAL_BASE_SEED (1000+)` with **`0` invariant violations** across every regime and test suite.

### Baseline `amm-eval` Suite (`EVAL_BASE_SEED = 1000`, 8 episodes/regime)

| Regime | Strategy Split (`adversarial_mm` / `pure_as` / `naive`) | Mean PnL (ticks) | Step Sharpe | Max DD | Audit |
|---|---|---:|---:|---:|---:|
| `benign` | `adversarial_mm` / `pure_as` / `naive` | **+1467.6** / +78.0 / +615.6 | **8.05** / -0.10 / 1.03 | **105.3** / 374.9 / 684.8 | PASS |
| `toxic_informed` | `adversarial_mm` / `pure_as` / `naive` | **+169.4** / -339.2 / -275.8 | **0.86** / -3.56 / -0.63 | **157.0** / 363.1 / 730.3 | PASS |
| `flash_crash` | `adversarial_mm` / `pure_as` / `naive` | **+186.5** / -337.1 / -131.0 | **1.20** / -3.85 / -0.49 | **97.6** / 371.1 / 713.9 | PASS |
| `spoofing` | `adversarial_mm` / `pure_as` / `naive` | **+543.1** / -309.8 / +1218.0 | **2.65** / -2.53 / 2.17 | **142.2** / 362.5 / 458.4 | PASS |
| `oos_stress_1999` | `adversarial_mm` / `pure_as` / `naive` | **+330.0** / -350.6 / -0.5 | **1.98** / -4.07 / -0.00 | **117.0** / 366.8 / 636.7 | PASS |

### Controlled 4-Way + Frozen LinUCB (`base_seed = 2000`, 8 episodes/suite)

| Suite | `agentic_mm` (LinUCB Frozen) Mean PnL / Sharpe / DD | Static `adversarial_mm` Mean PnL / Sharpe / DD | `pure_as_mm` / `naive_mm` Mean PnL |
|---|---|---|---|
| `benign` | **+1464.6 / 9.48 / 104.7** | +80.3 / 0.56 / 171.8 | -312.0 / +248.9 |
| `toxic_informed` | **+349.6 / 3.12 / 73.1** | +122.7 / 0.42 / 133.5 | -345.7 / -325.5 |
| `flash_crash` | +39.2 / 0.45 / **65.5** | **+92.1 / 0.77** / 83.2 | -362.1 / -64.6 |
| `spoofing` | **+451.9 / 3.14 / 80.9** | +59.4 / 0.40 / 153.4 | -330.2 / -38.9 |
| `dynamic_4phase` | **+692.8 / 5.08 / 100.1** | -3.6 / -0.03 / 180.8 | -326.4 / -648.4 |
| `oos_stress_2025` | +18.7 / **0.22** / **74.9** | -19.9 / -0.43 / 103.3 | -367.7 / -297.5 |

Full 24-episode OOS results (`base_seed=1500`), 48-episode 4-way CI95 metrics, and `cProfile`/`tracemalloc` benchmarks (`0.451 MB` peak memory) are detailed in [docs/benchmarks.md](docs/benchmarks.md).

---

## Ready-to-Implement Integration & Quick Start

### 1. Plugging In a Live Venue Connector (`TournamentAdapter` + `AgentRunner`)

Subclass `TournamentAdapter` ([`src/amm/adapter.py`](src/amm/adapter.py)) to wire your exchange WebSocket/REST feed directly into the fail-safe runner without touching strategy or risk code:

```python
from pathlib import Path
from amm.adapter import AgentRunner, TournamentAdapter
from amm.bandit import LinUCBStrategyBandit
from amm.hybrid import AgenticMarketMaker
from amm.types import AgentConfig, QuoteIntent

class ExchangeVenueAdapter(TournamentAdapter):
    def poll(self) -> dict | None:
        ...  # Return L2 order book, recent_trades, recent_fills, inventory, cash_ticks

    def send_quotes(self, quotes: QuoteIntent) -> None:
        ...  # Translate None bid/ask into side cancel, integer ticks to venue prices

cfg = AgentConfig(agent_id="mm_prod_candidate", max_inventory=40, max_drawdown_ticks=350.0)
bandit = LinUCBStrategyBandit.load_checkpoint(Path("checkpoints/contextual_bandit.json"))
strategy = AgenticMarketMaker(base_config=cfg, bandit=bandit, freeze_learning=True, async_supervision=True)

runner = AgentRunner(adapter=ExchangeVenueAdapter(), strategy=strategy, config=cfg)
# Call runner.step() in your event loop; call runner.shutdown() on SIGTERM to pull resting quotes.
```

### 2. One-Command Execution

**Windows PowerShell (Full Validation, Training, Benchmarking & Dashboard):**
```powershell
uv sync --frozen; if ($?) { uv run --frozen pytest -v }; if ($?) { uv run --frozen python benchmarks/train_bandit.py }; if ($?) { uv run --frozen python benchmarks/benchmark_4way.py }; if ($?) { uv run --frozen amm-eval }
```

**Linux / macOS (`bash` / `Makefile`):**
```bash
uv sync --frozen && uv run --frozen pytest -v && uv run --frozen amm-eval --health-check && uv run --frozen amm-eval
```
*Make shortcuts:* `make run`, `make test`, `make health`, `make bench`, `make tune`.

**Docker / Compose:**
```powershell
docker compose up --build --abort-on-container-exit; if ($?) { docker compose down }
```
```powershell
docker build -t amm-agent:latest .; if ($?) { docker run --rm -v "${PWD}/reports:/app/reports" amm-agent:latest }
```

### 3. Training & Benchmark Entry Points

- `uv run --frozen python benchmarks/train_bandit.py` — Trains disjoint LinUCB on `TRAIN_SEEDS (100..107)`, validates on `VAL_SEEDS (500..503)`, and saves verified JSON checkpoints under `checkpoints/`.
- `uv run --frozen python benchmarks/evaluate_oos.py` — Runs the untouched out-of-sample evaluation (`base_seed=1500+`).
- `uv run --frozen python benchmarks/benchmark_4way.py` — Runs the controlled 4-way tournament + `cProfile`/`tracemalloc` profiler (`reports/benchmark_4way.json`, `reports/performance_profile.json`, `reports/agent_decision_log.json`).
- `uv run --frozen amm-eval` — Generates core tournament results and the HTML dashboard (`reports/benchmark_report.html`).

---

## Future Scope & Production Roadmap

The quantitative quoting core, supervisory orchestrator, pre-trade risk enforcement, and simulation harness are validated offline (`52` passing `pytest`/`hypothesis` tests, `0` invariant violations). Advancing the system from validated simulation to live exchange deployment involves four focused engineering tracks:

| Horizon | Track | Planned Engineering Deliverables |
|---|---|---|
| **Phase 1 — Transport** | **Exchange Connectivity & Reconciliation** | Concrete async WebSocket/REST `TournamentAdapter` implementations; idempotent client-order-ID state machine; queue-priority aware cancel/replace diffing; venue fee/balance reconciliation |
| **Phase 2 — Latency** | **Native Hot-Path Acceleration** | Port `LimitOrderBook` matching and rolling `ToxicityEstimator` updates to a `Rust`/`PyO3` module with fixed-size ring buffers for `100k+` msg/s throughput with minimal GC jitter |
| **Phase 3 — MLOps** | **Observability & Safe Model Promotion** | Export `AgentRunner.health_status()` and orchestrator telemetry to Prometheus/OpenTelemetry; enforce automated shadow-paper gates and `.prev.json` rollback checks before promoting new LinUCB checkpoints |
| **Phase 4 — Portfolio** | **Multi-Asset & Continuous Regime Adaptation** | Extend `RiskGuard` with cross-asset correlation/net-delta caps; add drift detection on live fill markouts to trigger offline retraining on newly captured replay tapes |
