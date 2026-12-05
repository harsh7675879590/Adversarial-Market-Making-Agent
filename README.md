# Adversarial Market-Making Agent

Submission for **Yubi Engineering Campus Challenge — Problem 3**.

An automated market-making agent and deterministic price-time priority Limit Order Book simulator designed to quote two-sided markets profitably under adverse selection, informed sniping, cascade sweeps, and quote-stuffing/spoofing.

## Architecture Overview

```text
  L2Snapshot + Tape + Fills + Cancel/Trade Ratio
                        │
                        ▼
        ┌───────────────────────────────┐
        │      ToxicityEstimator        │  EWMA vol, L1+trade OFI, volume-bucketed VPIN,
        └───────────────┬───────────────┘  4-step post-fill markout, spoof dampening
                        │
                        ▼
        ┌───────────────────────────────┐
        │    AdversarialMarketMaker     │  Non-linear Avellaneda-Stoikov skew,
        └───────────────┬───────────────┘  asymmetric spread widening, VPIN halt
                        │
                        ▼
        ┌───────────────────────────────┐
        │          RiskGuard            │  Hard inventory cap, NaN/inf drop, collar,
        └───────────────┬───────────────┘  post-only clamp, sticky drawdown halt
                        │
                        ▼
         LimitOrderBook / TournamentAdapter
```

### Core Design Choices
- **Integer ticks and lots:** All prices and sizes in the LOB and ledger use integer ticks (`tick_size = 0.01`) and lots to prevent floating-point drift in matching and accounting.
- **No oracle leakage:** Strategies implement `MarketMakerStrategy` (`src/amm/types.py`) and only receive public `L2Snapshot`, trade tape, own fills, inventory, equity, and cancel-to-trade ratio—never the simulator's latent fundamental price.
- **Independent risk boundary:** `RiskGuard` (`src/amm/risk.py`) sanitizes every `QuoteIntent` outside the strategy, guaranteeing $|q_t \pm \text{qty}| \le Q_{\max}$, `bid < ask`, post-only touch safety, finite bounds, and drawdown kill-switch flattening even under buggy or adversarial strategy outputs.
- **Disjoint tune/eval seeds:** Parameter calibration (`benchmarks/tune.py`) runs strictly on `TUNE_SEEDS` (`0..5`), while evaluation defaults to `EVAL_BASE_SEED = 1000` with explicit overlap assertions.

## Repository Layout

```text
.
├── README.md                  # Architecture, setup, and run commands
├── SUBMISSION.md              # Technical write-up (<= 800 words, Yubi template)
├── Dockerfile                 # Non-root Python 3.12.4 container image
├── compose.yaml               # Service config mounting ./reports -> /app/reports
├── Makefile                   # Convenience targets for Unix environments
├── pyproject.toml             # Pinned dependencies (numpy, pytest, hypothesis)
├── uv.lock                    # Locked dependency graph
├── .github/workflows/ci.yml   # Automated CI pipeline
├── benchmarks/tune.py         # Grid search on TUNE_SEEDS (0..5) only
├── src/amm/
│   ├── types.py               # Tick/lot types, configs, MarketMakerStrategy protocol
│   ├── lob.py                 # FIFO price-time LOB, cancel-resting STP, agent ledgers
│   ├── risk.py                # Pre-trade RiskGuard safety layer
│   ├── toxicity.py            # Volatility, OFI, O(1) VPIN, markout, spoof estimator
│   ├── strategy.py            # AdversarialMarketMaker + Pure A-S & Naive baselines
│   ├── adversaries.py         # Noise, informed sniper, cascade sweeper, spoofer, OOS
│   ├── simulator.py           # Head-to-head runner, 95% CI, zero-sum checks
│   ├── adapter.py             # TournamentAdapter, parse_observation, AgentRunner
│   └── cli.py                 # `amm-eval` CLI + JSON & HTML tear-sheet generator
└── tests/
    ├── test_lob.py            # Matching priority, STP, accounting identity
    ├── test_strategy_and_risk.py
    ├── test_invariants_property.py  # Hypothesis fuzzing, evil strategy, replay
    ├── test_adapter.py        # Malformed/crossed/stale feed recovery
    ├── test_security.py       # VPIN O(1) DoS, NaN/inf, XSS escaping, exception isolation
    └── test_audit_regressions.py  # Reference math, boundaries, concurrency, CLI parity
```

## Quick Start

### Windows PowerShell
```powershell
uv sync --frozen; if ($?) { uv run --frozen pytest -v }; if ($?) { uv run --frozen amm-eval }
```

### Linux / macOS
```bash
uv run --frozen pytest -v && uv run --frozen amm-eval
```
With `make` installed: `make run`, `make test`, or `make tune`.

### Docker / Compose
Ensure Docker Desktop is running, then run:
```powershell
docker compose up --build --abort-on-container-exit; if ($?) { docker compose down }
```
Or via plain Docker CLI with the `./reports` bind mount:
```powershell
docker build -t yubi-amm:latest .; if ($?) { docker run --rm -v "${PWD}/reports:/app/reports" yubi-amm:latest }
```

### CLI Options & Outputs
`amm-eval` finishes in under 20 seconds and accepts `--episodes` (default `8`), `--seed` (default `1000`), and `--report-dir` (default `reports`). Outputs:
- `reports/benchmark_results.json` — per-regime quantitative metrics and risk audit counters
- `reports/benchmark_report.html` — self-contained HTML dashboard (KPI cards, key findings, filterable benchmark table, JSON export, and dual VPIN/inventory plots)

## Connecting a Live Tournament Feed

Implement `TournamentAdapter` (`poll()` and `send_quotes()`) in [src/amm/adapter.py](src/amm/adapter.py) and drive execution through `AgentRunner`:

```python
from amm.adapter import AgentRunner, TournamentAdapter
from amm.strategy import AdversarialMarketMaker

runner = AgentRunner(MyTournamentAdapter(), AdversarialMarketMaker())
while True:
    runner.step()
```

`parse_observation` rejects `None`, non-int/boolean prices, negative quantities, crossed books (`best_bid >= best_ask`), `NaN`/`inf` floats, oversized L2 payloads, and backward timestamps; any bad tick or uncaught exception pulls all resting quotes automatically.
