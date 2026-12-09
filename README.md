<div align="center">

# Adversarial Market-Making Agent (Hybrid Agentic System)

**Quantitative Software Challenge — Problem 3**

<p>
  <img src="https://img.shields.io/badge/Software_Challenge-Problem_3-3157A4?style=flat-square" alt="Software Challenge Problem 3" />
  <img src="https://img.shields.io/badge/Python-3.12.4-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12.4" />
  <img src="https://img.shields.io/badge/Dependencies-uv_locked-DE5FE9?style=flat-square" alt="uv locked" />
  <img src="https://img.shields.io/badge/Tests-52_Passing-15803D?style=flat-square" alt="52 Tests Passing" />
  <img src="https://img.shields.io/badge/Invariants-0_Violations-15803D?style=flat-square" alt="0 Invariant Violations" />
  <img src="https://img.shields.io/badge/Docker-Non--Root_Compose-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker Ready" />
  <img src="https://img.shields.io/badge/CI-GitHub_Actions-2088FF?style=flat-square&logo=github-actions&logoColor=white" alt="GitHub Actions CI" />
</p>

A deterministic **Adversarial Market-Making Engine** and FIFO **Limit Order Book (LOB)** simulator paired with a dual-clock **5-Agent Supervisory System** and **LinUCB Contextual Bandit**, maintaining hard pre-trade risk invariants while adapting cleanly across dynamic adversarial regimes.

</div>

---

## Live Evaluation Dashboard Preview

Generated automatically by `amm-eval` (`reports/benchmark_report.html`), displaying core tournament metrics, synchronized VPIN/inventory telemetry, 4-way baseline comparison, LinUCB training convergence, and structured agent decision logs:

![Adversarial Market-Making Evaluation Dashboard](docs/assets/dashboard_preview.png)

---

## Dual-Clock Hybrid Architecture

The latency-sensitive execution kernel runs deterministically every tick (`p50 ~70 us`), isolated from the 7-stage supervisory orchestrator (`Observe -> Analyze -> Decide -> Validate -> Apply -> Evaluate -> Learn`):

```mermaid
flowchart LR
    LOB["LimitOrderBook (FIFO, STP, Integer Ticks)"] -->|"L2Snapshot + Tape + Fills + C2T"| FAST["Fast Plane (ToxicityEstimator + Active Strategy)"]
    FAST -->|"QuoteIntent"| GUARD["RiskGuard (|Q|<=40, bid<ask, Post-Only, Collar, Drawdown Halt)"]
    GUARD -->|"Sanitized Quotes"| LOB
    FLOW["AdversarialFlowEngine (Noise, Informed, Cascade, Spoofer)"] -->|"Aggressive & Spoof Orders"| LOB

    FAST -->|"WindowTelemetry (Every W Steps)"| ORCH["AgentOrchestrator (7-Phase Coordinator + Conflict Resolution)"]
    ORCH -->|"MarketAnalyst / Selector + LinUCB / Param / Risk / Perf"| GATE["PolicyEnvelope + Tighten-Only Veto + Shadow Gate"]
    GATE -->|"ActivePolicy + PolicyTape"| FAST
```

### Module & Report Map

| Module / Artifact | Responsibility | Key Guarantees / Scope |
|---|---|---|
| `src/amm/types.py` | Domain models & `MarketMakerStrategy` | Integer ticks/lots; finite bounds check in `__post_init__` |
| `src/amm/lob.py` | FIFO LOB & `AgentLedger` | `O(1)` cancel via `OrderedDict`; Cancel-Resting STP; zero-sum accounting |
| `src/amm/toxicity.py` | Microstructure risk telemetry | `O(1)` VPIN bucket burst handling (CPU-DoS safe); bounded markout queue |
| `src/amm/strategy.py` | `AdversarialMarketMaker`, `AvellanedaStoikovBaseline`, `NaiveSymmetricMarketMaker` | Closed-form A-S inventory skew, asymmetric spread widening, VPIN circuit breaker |
| `src/amm/risk.py` | Independent `RiskGuard` | Hard `±Q_max`, resting exposure clamp, post-only, collars, sticky drawdown halt |
| `src/amm/adversaries.py` | Adversarial flow & regime generator | Multi-phase `set_regime` switching; `make_out_of_sample_regime` generator |
| `src/amm/simulator.py` | Tournament & OOS evaluation engine | Disjoint seed enforcement; exact `ddof=1` Sharpe & Student-t CI95; `fill_rate` & maker ratio |
| `src/amm/hybrid.py` & `src/amm/orchestrator.py` | 5 supervisory agents & 7-stage `AgentOrchestrator` | Dual-clock isolation, conflict resolution, tighten-only risk, rollback, `PolicyTape` replay |
| `src/amm/bandit.py` | Disjoint LinUCB Contextual Bandit | Bounded features, non-finite rejection, degenerate collapse checks, JSON checkpoints |
| `src/amm/llm_reasoner.py` | Optional OpenAI/Gemini REST adapter | Numeric-only prompts, single-call `BatchedLLMSupervisor`, key redaction, timeout fallback |
| `src/amm/adapter.py` & `src/amm/cli.py` | Feed boundary & HTML/JSON dashboard | Strict feed/L1-L2/LRU dedup (`RLock`); atomic `os.replace` artifacts & observability UI |

*Detailed Engineering Reports:* [BUG_AUDIT_REPORT.md](BUG_AUDIT_REPORT.md) · [AGENTIC_ARCHITECTURE.md](AGENTIC_ARCHITECTURE.md) · [TRAINING_REPORT.md](TRAINING_REPORT.md) · [EVALUATION_REPORT.md](EVALUATION_REPORT.md) · [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)

---

## Core Tournament & Controlled 4-Way Benchmarks

All evaluations use strictly disjoint seeds: `TUNE_SEEDS (0..5)`, `TRAIN_SEEDS (100..107)`, `VAL_SEEDS (500..503)`, and untouched `EVAL_BASE_SEED (1000+)` with **`0` invariant violations** across all suites.

### Baseline `amm-eval` Suite (`EVAL_BASE_SEED = 1000`, 8 episodes/regime)

| Regime | Strategy | Mean PnL (±95% CI) | Step Sharpe | Max DD | Max \|Q\| | Audit |
|---|---|---:|---:|---:|---:|---:|
| `benign` | `adversarial_mm` / `pure_as` / `naive` | **+1467.6** / +78.0 / +615.6 | **8.05** / -0.10 / 1.03 | **105.3** / 374.9 / 684.8 | 13 / 14 / 40 | PASS |
| `toxic_informed` | `adversarial_mm` / `pure_as` / `naive` | **+169.4** / -339.2 / -275.8 | **0.86** / -3.56 / -0.63 | **157.0** / 363.1 / 730.3 | 7 / 7 / 40 | PASS |
| `flash_crash` | `adversarial_mm` / `pure_as` / `naive` | **+186.5** / -337.1 / -131.0 | **1.20** / -3.85 / -0.49 | **97.6** / 371.1 / 713.9 | 8 / 8 / 40 | PASS |
| `spoofing` | `adversarial_mm` / `pure_as` / `naive` | **+543.1** / -309.8 / +1218.0 | **2.65** / -2.53 / 2.17 | **142.2** / 362.5 / 458.4 | 10 / 9 / 40 | PASS |
| `oos_stress_1999` | `adversarial_mm` / `pure_as` / `naive` | **+330.0** / -350.6 / -0.5 | **1.98** / -4.07 / -0.00 | **117.0** / 366.8 / 636.7 | 8 / 8 / 40 | PASS |

### Controlled 4-Way + LinUCB Agentic Comparison (`base_seed = 2000`, 8 episodes/suite)

| Suite | `agentic_mm` (LinUCB Frozen) Mean PnL / Sharpe / DD | Static `adversarial_mm` Mean PnL / Sharpe / DD | `pure_as_mm` / `naive_mm` Mean PnL |
|---|---|---|---|
| `benign` | **+1464.6 / 9.48 / 104.7** | +80.3 / 0.56 / 171.8 | -312.0 / +248.9 |
| `toxic_informed` | **+349.6 / 3.12 / 73.1** | +122.7 / 0.42 / 133.5 | -345.7 / -325.5 |
| `flash_crash` | +39.2 / 0.45 / **65.5** | **+92.1 / 0.77** / 83.2 | -362.1 / -64.6 |
| `spoofing` | **+451.9 / 3.14 / 80.9** | +59.4 / 0.40 / 153.4 | -330.2 / -38.9 |
| `dynamic_4phase` | **+692.8 / 5.08 / 100.1** | -3.6 / -0.03 / 180.8 | -326.4 / -648.4 |
| `oos_stress_2025` | +18.7 / **0.22** / **74.9** | -19.9 / -0.43 / 103.3 | -367.7 / -297.5 |

---

## One-Command Quick Start

### Windows PowerShell (Full Pipeline)
```powershell
uv sync --frozen; if ($?) { uv run --frozen pytest -v }; if ($?) { uv run --frozen python benchmarks/train_bandit.py }; if ($?) { uv run --frozen python benchmarks/benchmark_4way.py }; if ($?) { uv run --frozen amm-eval }
```

### Linux / macOS (`bash`)
```bash
uv sync --frozen && uv run --frozen pytest -v && uv run --frozen amm-eval --health-check && uv run --frozen amm-eval
```
With `make`: `make run`, `make test`, `make health`, `make bench`, or `make tune`.

### Docker & Docker Compose
```powershell
docker compose up --build --abort-on-container-exit; if ($?) { docker compose down }
```
Or plain Docker:
```powershell
docker build -t amm-agent:latest .; if ($?) { docker run --rm -v "${PWD}/reports:/app/reports" amm-agent:latest }
```

---

## Benchmarks, Training & Live Adapter

- `uv run --frozen python benchmarks/train_bandit.py` — Trains LinUCB on `TRAIN_SEEDS (100..107)`, validates on `VAL_SEEDS (500..503)`, and writes `checkpoints/contextual_bandit.json` & `checkpoints/training_metrics.json`.
- `uv run --frozen python benchmarks/evaluate_oos.py` — Evaluates the frozen checkpoint across untouched `base_seed=1500+` suites (`reports/oos_evaluation.json`).
- `uv run --frozen python benchmarks/benchmark_4way.py` — Runs the controlled 4-way tournament + `cProfile`/`tracemalloc` profiler (`reports/benchmark_4way.json`, `reports/performance_profile.json`, `reports/agent_decision_log.json`).
- `uv run --frozen amm-eval` — Runs core suite evaluation and builds the interactive HTML dashboard (`reports/benchmark_report.html`).

---

## Known Scope & Limitations
- **Research & Simulation Only (Not Live-Trading Ready):** Subclass `TournamentAdapter` ([src/amm/adapter.py](src/amm/adapter.py)) with real exchange WebSocket/REST connectivity, balance reconciliation, and queue-priority diffing before paper or production trading.
- **10x Scale Path:** At `100k+` msgs/sec, Python's GIL and per-step allocations bottleneck throughput; hot LOB and signal paths can be ported cleanly to Rust/PyO3 behind the existing `MarketMakerStrategy` boundary.
