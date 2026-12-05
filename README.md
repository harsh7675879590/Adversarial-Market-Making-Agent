<div align="center">

# Adversarial Market-Making Agent

**Yubi Engineering Campus Challenge — Problem 3**
Deterministic market-making engine, price-time priority Limit Order Book (LOB) simulator, and risk-guarded tournament runner for the **Yubi Engineering Campus Challenge (Problem 3)**.

<p>
  <img src="https://img.shields.io/badge/Yubi_Challenge-Problem_3-3157A4?style=flat-square" alt="Yubi Challenge Problem 3" />
  <img src="https://img.shields.io/badge/Python-3.12.4-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12.4" />
  <img src="https://img.shields.io/badge/Dependencies-uv_locked-DE5FE9?style=flat-square" alt="uv locked" />
  <img src="https://img.shields.io/badge/Tests-30_Passing-15803D?style=flat-square" alt="30 Tests Passing" />
  <img src="https://img.shields.io/badge/Invariants-0_Violations-15803D?style=flat-square" alt="0 Invariant Violations" />
  <img src="https://img.shields.io/badge/Docker-Non--Root_Compose-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker Ready" />
  <img src="https://img.shields.io/badge/CI-GitHub_Actions-2088FF?style=flat-square&logo=github-actions&logoColor=white" alt="GitHub Actions CI" />
</p>
[![CI](https://github.com/harsh7675879590/Adversarial-Market-Making-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/harsh7675879590/Adversarial-Market-Making-Agent/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12.4-blue?style=flat-square)
![uv](https://img.shields.io/badge/packaging-uv-informational?style=flat-square)

A deterministic, low-latency **Adversarial Market-Making Agent** and price-time priority **Limit Order Book (LOB)** simulator designed to capture spread from uninformed flow while defending against informed snipers, cascade sweepers, and quote-stuffing spoofers under strict pre-trade safety invariants.
---

</div>
## Overview

`amm` models two-sided quoting under adverse selection: informed fair-value snipers, cascade sweepers, and quote-stuffing spoofers competing against market makers on a shared LOB with maker rebates (`-0.5 bps`) and taker fees (`2.0 bps`).

- **Integer-tick accounting:** Prices and sizes use discrete ticks (`0.01`) and lots to prevent floating-point drift in matching and double-entry ledgers.
- **No oracle leakage:** Strategies implement `MarketMakerStrategy` and observe only `L2Snapshot`, trade tape, own fills, inventory, equity, and cancel-to-trade ratio.
- **Independent pre-trade risk:** `RiskGuard` wraps every quote outside strategy code (`|q +/- qty| <= Q_max`, `bid < ask`, post-only touch clamping, finite/collar drops, sticky drawdown kill-switch).
- **Disjoint tune/eval hygiene:** `benchmarks/tune.py` calibrates on `TUNE_SEEDS (0..5)`; `amm-eval` evaluates on `EVAL_BASE_SEED = 1000` with explicit overlap assertions.

---

## Live Evaluation Dashboard Preview
## Evaluation Dashboard Preview

Generated automatically by `amm-eval` (`reports/benchmark_report.html`) from real tournament telemetry (`Eval seed 1000`, `Trace seed 1777`, `0` invariant violations):
`amm-eval` generates `reports/benchmark_results.json` and a self-contained report at `reports/benchmark_report.html` (`Eval seed 1000`, `Trace seed 1777`):

![Adversarial Market-Making Evaluation Dashboard](docs/assets/dashboard_preview.png)

---

## System Architecture
## Architecture

```mermaid
flowchart LR
    LOB["LimitOrderBook (FIFO, STP, Integer Ticks)"] -->|"L2Snapshot + Tape + Fills + C2T"| TOX["ToxicityEstimator (EWMA Vol, OFI, O(1) VPIN, Markout, Spoof)"]
    TOX -->|"ToxicitySignals"| STRAT["AdversarialMarketMaker (Non-linear A-S + Asymmetric Spread + VPIN Halt)"]
    STRAT -->|"QuoteIntent"| GUARD["RiskGuard (|Q|<=40, bid<ask, Post-Only, Collar, Drawdown Halt)"]
    GUARD -->|"Sanitized Quotes"| LOB
    FLOW["AdversarialFlowEngine (Noise, Informed Sniper, Cascade, Spoofer)"] -->|"Aggressive & Spoof Orders"| LOB
    EXT["Live Tournament API"] <-->|"poll() / send_quotes()"| ADAPTER["TournamentAdapter + AgentRunner (Fail-Safe Pull on Bad Feed)"]
    ADAPTER --> STRAT
```

### Module & Invariant Map
### Module Map

| Module | Responsibility | Key Guarantees |
| Module | Role | Key Guarantees |
|---|---|---|
| `src/amm/types.py` | Domain models & `MarketMakerStrategy` protocol | Integer ticks/lots; `__post_init__` bounds validation; no oracle fields exposed |
| `src/amm/lob.py` | FIFO price-time LOB & `AgentLedger` | `O(1)` cancel via `OrderedDict`; Cancel-Resting STP (`stp_enabled=True`); zero-sum cash & inventory |
| `src/amm/toxicity.py` | Microstructure telemetry estimator | `O(1)` VPIN bucket accounting (CPU-DoS safe); bounded markout queue; spoof dampening |
| `src/amm/strategy.py` | `AdversarialMarketMaker`, `AvellanedaStoikovBaseline`, `NaiveSymmetricMarketMaker` | Spoof-dampened fair value; non-linear inventory skew; directional asymmetric spread widening |
| `src/amm/risk.py` | Strategy-independent `RiskGuard` | Hard `|q +/- qty| <= Q_max`; `NaN`/`inf`/bool rejection; collar & post-only enforcement; sticky drawdown halt |
| `src/amm/adversaries.py` | Order-flow ecosystem & `oos_stress` generator | Latent fundamental jump-diffusion; noise, informed sniper, cascade sweeper, spoofer |
| `src/amm/simulator.py` | Head-to-head tournament & metrics aggregator | Disjoint `TUNE_SEEDS (0..5)` vs `EVAL_BASE_SEED (1000+)`; `ddof=1` Sharpe; exact Student-t 95% CI |
| `src/amm/adapter.py` | `TournamentAdapter`, `parse_observation`, `AgentRunner` | Strict payload/L2-order/timestamp validation; fill deduplication; fail-safe pull on exceptions |
| `src/amm/cli.py` | `amm-eval` entrypoint & report builder | Atomic `os.replace` JSON/HTML writes; XSS-escaped inline JSON; `N/A` empty-state handling |
| `src/amm/types.py` | Domain models & `MarketMakerStrategy` | Integer ticks/lots; `__post_init__` bounds validation; no oracle fields |
| `src/amm/lob.py` | FIFO price-time LOB & `AgentLedger` | `O(1)` cancel via `OrderedDict`; Cancel-Resting STP; zero-sum cash & inventory |
| `src/amm/toxicity.py` | Microstructure telemetry | `O(1)` VPIN bucket accounting; bounded markout queue (`4096`); spoof dampening |
| `src/amm/strategy.py` | `AdversarialMarketMaker` + baselines | Spoof-dampened fair anchor; non-linear inventory skew; asymmetric toxic widening |
| `src/amm/risk.py` | Strategy-independent `RiskGuard` | Hard `Q_max` cap; `NaN`/`inf`/bool rejection; collar & post-only checks; drawdown halt |
| `src/amm/adversaries.py` | Synthetic flow & `oos_stress` generator | Latent fair value jumps; noise, informed sniper, cascade sweeper, spoofer |
| `src/amm/simulator.py` | Tournament runner & metrics engine | Disjoint tune/eval seeds; `ddof=1` step Sharpe; Student-t 95% CI; zero-sum assertions |
| `src/amm/adapter.py` | `TournamentAdapter`, parser, `AgentRunner` | Strict L2/timestamp validation; bounded FIFO fill dedup; `shutdown()` & `health_status()` |
| `src/amm/cli.py` | `amm-eval` CLI & report writer | Atomic `os.replace` writes; XSS-escaped JSON; `--health-check` probe; `N/A` states |

---

## Verified Benchmark Summary (`EVAL_BASE_SEED = 1000`)
## Quick Start

Evaluated head-to-head on a shared LOB (`8` episodes/regime, `1,200` steps/episode, `tick_size = 0.01`, maker rebate `-0.5 bps`, taker fee `2.0 bps`):

| Regime | Strategy | Mean PnL (±95% CI) | Step Sharpe | Max DD | Max \|Q\| | p99 Latency | Audit |
|---|---|---:|---:|---:|---:|---:|---:|
| `benign` | `adversarial_mm` | **+1467.6 (±753.2)** | **8.05** | **105.3** | 13 | 75.2 us | PASS |
| `benign` | `pure_as_mm` / `naive_mm` | +78.0 / +615.6 | -0.10 / 1.03 | 374.9 / 684.8 | 14 / 40 | 20.5 / 15.8 us | PASS |
| `toxic_informed` | `adversarial_mm` | **+169.4 (±102.2)** | **0.86** | **156.7** | 7 | 61.1 us | PASS |
| `toxic_informed` | `pure_as_mm` / `naive_mm` | -339.2 / -275.8 | -3.56 / -0.63 | 363.1 / 730.3 | 7 / 40 | 16.2 / 11.6 us | PASS |
| `flash_crash` | `adversarial_mm` | **+186.5 (±169.3)** | **1.18** | **97.6** | 8 | 55.1 us | PASS |
| `spoofing` | `adversarial_mm` | **+543.1 (±240.1)** | **2.65** | **142.2** | 10 | 63.6 us | PASS |
| `oos_stress_1999` | `adversarial_mm` | **+330.0 (±119.8)** | **1.97** | **117.0** | 8 | 56.1 us | PASS |

- **30 automated tests** (`pytest` + `hypothesis` property fuzzing, `_EvilStrategy` containment, independent pure-Python reference math verification, 4-thread concurrency isolation, security/DoS/XSS tests, and CLI/tune integration).
- **Zero invariant violations** across all 40 evaluation episodes (`5.91s` runtime).

---

## One-Command Quick Start

### Windows PowerShell
### Local (`uv`)
Windows PowerShell:
```powershell
uv sync --frozen; if ($?) { uv run --frozen pytest -v }; if ($?) { uv run --frozen amm-eval }
```

### Linux / macOS (`bash`)
Linux / macOS:
```bash
uv run --frozen pytest -v && uv run --frozen amm-eval
uv sync --frozen && uv run --frozen pytest -v && uv run --frozen amm-eval
```
With `make` installed: `make run`, `make test`, `make bench`, or `make tune`.

### Docker & Docker Compose
Ensure Docker Desktop is running, then run (mounts `./reports` automatically):
Useful commands:
- `uv run --frozen amm-eval --health-check` — fast operational smoke check (configs, LOB, `RiskGuard`, report path).
- `uv run --frozen amm-eval --episodes 8 --seed 1000 --report-dir reports` — run full benchmark suite.
- `uv run --frozen python benchmarks/tune.py --steps 1200` — parameter grid search on `TUNE_SEEDS (0..5)`.

### Docker / Compose
```powershell
docker compose up --build --abort-on-container-exit; if ($?) { docker compose down }
```
Or via plain Docker CLI:
Or plain Docker CLI:
```powershell
docker build -t yubi-amm:latest .; if ($?) { docker run --rm -v "${PWD}/reports:/app/reports" yubi-amm:latest }
```

### CLI & Tuning Options
- `amm-eval --episodes 8 --seed 1000 --report-dir reports` — writes `reports/benchmark_results.json` and `reports/benchmark_report.html`.
- `uv run --frozen python benchmarks/tune.py --steps 1200` — parameter grid search strictly on `TUNE_SEEDS (0..5)`.

---

## Repository Layout
## Benchmark Summary (`EVAL_BASE_SEED = 1000`)

```text
.
├── README.md                       # Architecture, badges, dashboard preview, and runbooks
├── SUBMISSION.md                   # <= 800-word technical report (Yubi template)
├── Dockerfile                      # Non-root Python 3.12.4 container image
├── compose.yaml                    # Compose service mounting ./reports -> /app/reports
├── Makefile                        # Unix convenience targets (run, test, bench, tune)
├── pyproject.toml                  # Strictly pinned dependencies (numpy, pytest, hypothesis)
├── uv.lock                         # Exact locked dependency graph
├── .github/workflows/ci.yml        # GitHub Actions CI with concurrency & uv caching
├── docs/assets/
│   └── dashboard_preview.png       # Rendered capture of reports/benchmark_report.html
├── benchmarks/
│   └── tune.py                     # Grid search restricted to TUNE_SEEDS (0..5)
├── src/amm/
│   ├── __init__.py
│   ├── types.py                    # Tick/lot types, config validation, strategy protocol
│   ├── lob.py                      # FIFO LimitOrderBook, STP, double-entry ledger
│   ├── risk.py                     # Pre-trade RiskGuard safety boundary
│   ├── toxicity.py                 # EWMA vol, OFI, O(1) VPIN, markout, spoof dampening
│   ├── strategy.py                 # AdversarialMarketMaker + Pure A-S & Naive baselines
│   ├── adversaries.py              # Adversarial flow agents & out-of-sample stress regime
│   ├── simulator.py                # Tournament harness, Student-t CI95, zero-sum checks
│   ├── adapter.py                  # TournamentAdapter, strict parser, AgentRunner
│   └── cli.py                      # CLI evaluator & atomic JSON/HTML tear-sheet writer
└── tests/
    ├── test_lob.py                 # Matching priority, STP, accounting identity
    ├── test_strategy_and_risk.py   # VPIN, markout, spoof skew, RiskGuard bounds
    ├── test_invariants_property.py # Hypothesis fuzzing, _EvilStrategy, replay determinism
    ├── test_adapter.py             # Malformed/crossed/stale feed recovery
    ├── test_security.py            # O(1) VPIN DoS, NaN/inf, XSS escaping, exception isolation
    └── test_audit_regressions.py   # Independent math parity, boundaries, concurrency, CLI
```
Head-to-head shared LOB tournament (`8` episodes/regime, `1,200` steps/episode, `tick_size = 0.01`, maker rebate `-0.5 bps`, taker fee `2.0 bps`):

| Regime | Strategy | Mean PnL (±95% CI) | Step Sharpe | Max DD | Max \|Q\| | p99 Latency | Audit |
|---|---|---:|---:|---:|---:|---:|---:|
| `benign` | `adversarial_mm` | **+1467.6 (±753.2)** | **8.05** | **105.3** | 13 | 64.7 us | PASS |
| `benign` | `pure_as_mm` / `naive_mm` | +78.0 / +615.6 | -0.10 / 1.03 | 374.9 / 684.8 | 14 / 40 | 17.2 / 13.5 us | PASS |
| `toxic_informed` | `adversarial_mm` | **+169.4 (±102.2)** | **0.86** | **156.7** | 7 | 62.3 us | PASS |
| `toxic_informed` | `pure_as_mm` / `naive_mm` | -339.2 / -275.8 | -3.56 / -0.63 | 363.1 / 730.3 | 7 / 40 | 18.8 / 12.3 us | PASS |
| `flash_crash` | `adversarial_mm` | **+186.5 (±169.3)** | **1.20** | **97.6** | 8 | 60.0 us | PASS |
| `spoofing` | `adversarial_mm` | **+543.1 (±240.1)** | **2.65** | **142.2** | 10 | 58.9 us | PASS |
| `oos_stress_1999` | `adversarial_mm` | **+330.0 (±119.8)** | **1.98** | **117.0** | 8 | 67.0 us | PASS |

---

## Connecting Yubi's Live Tournament API
## Live Tournament Integration

Subclass `TournamentAdapter` (`poll()` and `send_quotes()`) in [src/amm/adapter.py](src/amm/adapter.py) and execute via `AgentRunner`:
Subclass `TournamentAdapter` in [src/amm/adapter.py](src/amm/adapter.py) and run inside a `try/finally` shutdown wrapper so resting quotes are always pulled on exit:

```python
from amm.adapter import AgentRunner, TournamentAdapter
from amm.strategy import AdversarialMarketMaker

runner = AgentRunner(MyTournamentAdapter(), AdversarialMarketMaker())
while True:
    runner.step()
try:
    while True:
        runner.step()
finally:
    runner.shutdown()
```

Checklist when wiring the live transport:
1. Convert exchange prices/sizes to integer ticks and lots (`MarketConfig.tick_size`).
2. Set `AgentConfig.max_inventory` and `max_drawdown_ticks` to match tournament limits.
3. Monitor `runner.health_status()` (`bad_ticks`, `kill_switch_tripped`, `cumulative_fees_ticks`).
4. Malformed, `NaN`/`inf`, crossed (`best_bid >= best_ask`), unsorted L2, or non-increasing timestamp payloads automatically pull all resting quotes via `parse_observation`.
---

## Repository Structure

```text
.
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── compose.yaml
├── Makefile
├── pyproject.toml
├── uv.lock
├── .github/workflows/ci.yml
├── docs/assets/dashboard_preview.png
├── benchmarks/tune.py
├── src/amm/
│   ├── __init__.py
│   ├── types.py
│   ├── lob.py
│   ├── risk.py
│   ├── toxicity.py
│   ├── strategy.py
│   ├── adversaries.py
│   ├── simulator.py
│   ├── adapter.py
│   └── cli.py
└── tests/
    ├── test_lob.py
    ├── test_strategy_and_risk.py
    ├── test_invariants_property.py
    ├── test_adapter.py
    ├── test_security.py
    └── test_audit_regressions.py
```

---

## Known Limitations & 10x Scaling Path
- **Single-Instrument Simulation:** Evaluates one synthetic instrument with calibrated adversarial agents; live tournament participants may adapt dynamically.
- **10x Scale Bottlenecks:** At `100k+` messages/sec or multi-symbol concurrent books, Python's GIL, `bisect` ladder updates, and per-step `L2Snapshot` allocations become bottlenecks. **Remediation:** Port `LimitOrderBook` and `ToxicityEstimator` to Rust/PyO3 with ring buffers and zero-copy shared-memory views.
## Limitations & Production Roadmap
- **Transport boundary:** `TournamentAdapter` is abstract; concrete WebSocket/REST/FIX transport, authentication, and sequence-gap recovery must be wired to the target venue API.
- **Queue priority:** The strategy cancels and re-quotes each step (`cancel_existing=True`); live deployments should replace resting orders only when price/size drifts beyond a threshold.
- **10x throughput:** For multi-symbol or `100k+` msgs/sec feeds, port `LimitOrderBook` and `ToxicityEstimator` to Rust/PyO3 with fixed ring buffers.
