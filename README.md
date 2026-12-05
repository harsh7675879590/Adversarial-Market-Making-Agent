# Adversarial Market-Making Agent (Problem 3)

**Yubi Engineering Campus Challenge — Problem Statement 3**

A deterministic, low-latency market-making agent combining Avellaneda–Stoikov inventory-risk quoting with real-time order-flow toxicity defenses (**VPIN**, **L1+Trade OFI**, **post-fill adverse markout tracking**, and **spoof/cancel-burst dampening**), wrapped in a hard pre-trade `RiskGuard` and a fail-safe `TournamentAdapter`.

---

## Repository Layout

```text
.
├── README.md                  # Architecture overview and one-command execution
├── SUBMISSION.md              # Concise <=800-word technical report (Yubi template)
├── Dockerfile                 # Reproducible container definition (Python 3.12.4 + uv)
├── Makefile                   # `make run`, `make test`, `make tune`, `make docker-run`
├── pyproject.toml             # Pinned project metadata & dependencies
├── uv.lock                    # Exact locked dependency graph
├── .github/workflows/ci.yml   # Automated CI workflow
├── benchmarks/tune.py         # Grid search strictly on disjoint TUNE_SEEDS (0..5)
├── src/amm/
│   ├── types.py               # Integer-tick/lot domain types & MarketMakerStrategy protocol
│   ├── lob.py                 # Deterministic FIFO Limit Order Book + Self-Trade Prevention
│   ├── risk.py                # Pre-trade RiskGuard (inventory, NaN/inf, collar, post-only, drawdown)
│   ├── toxicity.py            # EWMA volatility, OFI, VPIN, markout, and spoof estimator
│   ├── strategy.py            # AdversarialMarketMaker + Pure A-S & Naive baselines
│   ├── adversaries.py         # Noise, informed sniper, cascade sweeper, spoofer, OOS regimes
│   ├── simulator.py           # Head-to-head tournament runner, 95% CI metrics, zero-sum checks
│   ├── adapter.py             # TournamentAdapter + strict parse_observation + fail-safe AgentRunner
│   └── cli.py                 # One-command CLI evaluator + JSON/HTML report generator
└── tests/
    ├── test_lob.py
    ├── test_strategy_and_risk.py
    ├── test_invariants_property.py
    └── test_adapter.py
```

---

## One-Command Execution

### Windows PowerShell (executes in ~10 seconds)
```powershell
uv sync --frozen; if ($?) { uv run --frozen pytest -v }; if ($?) { uv run --frozen amm-eval }
```

### Linux / macOS / CI (`bash`)
```bash
uv run --frozen pytest -v && uv run --frozen amm-eval
```
Or via `Makefile` (when `make` is installed): `make run`, `make test`, `make tune` (parameter grid search on `TUNE_SEEDS` only).

### Docker (start Docker Desktop first)
```powershell
docker build -t yubi-amm:latest .; if ($?) { docker run --rm -v "${PWD}/reports:/app/reports" yubi-amm:latest }
```
Or with Docker Compose (mounts `./reports` automatically):
```powershell
docker compose up --build --abort-on-container-exit
```

### Connecting Yubi’s Live Tournament API
Subclass `TournamentAdapter` in [src/amm/adapter.py](src/amm/adapter.py) (`poll()` and `send_quotes()`) and run `AgentRunner(adapter, AdversarialMarketMaker()).step()`. Malformed, crossed, negative, or stale feeds automatically pull all resting quotes via `parse_observation`.
