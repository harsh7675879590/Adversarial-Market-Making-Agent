# Adversarial Market-Making Agent (Problem 3)

**Yubi Engineering Campus Challenge — Problem Statement 3**

A deterministic, low-latency market-making agent combining Avellaneda–Stoikov inventory-risk quoting with real-time order-flow toxicity defenses (**VPIN**, **L1+Trade OFI**, **post-fill adverse markout tracking**, and **spoof/cancel-burst dampening**), wrapped in a hard pre-trade `RiskGuard` and evaluated on a price-time priority Limit Order Book against adversarial flow.

---

## Repository Layout

```text
.
├── README.md              # Architecture overview and one-command execution
├── SUBMISSION.md          # Concise <=800-word technical report (Yubi template)
├── Dockerfile             # Reproducible container definition (Python 3.12.4 + uv)
├── Makefile               # `make run`, `make test`, `make docker-run`
├── pyproject.toml         # Pinned project metadata & dependencies
├── uv.lock                # Exact locked dependency graph
├── src/amm/
│   ├── types.py           # Integer-tick/lot domain types & MarketMakerStrategy protocol
│   ├── lob.py             # Deterministic FIFO Limit Order Book + Self-Trade Prevention
│   ├── risk.py            # Pre-trade RiskGuard (inventory, collar, crossed-quote, drawdown)
│   ├── toxicity.py        # EWMA volatility, OFI, VPIN, markout, and spoof estimator
│   ├── strategy.py        # AdversarialMarketMaker + Pure A-S & Naive baselines
│   ├── adversaries.py     # Noise, informed sniper, cascade sweeper, spoofer, OOS regimes
│   ├── simulator.py       # Head-to-head tournament runner & metrics aggregator
│   └── cli.py             # One-command CLI evaluator + JSON/HTML report generator
└── tests/
    ├── test_lob.py
    ├── test_strategy_and_risk.py
    └── test_invariants_property.py
```

---

## One-Command Execution

### Local (`uv`, executes in ~7 seconds)
```bash
uv run --frozen pytest -v && uv run --frozen amm-eval
```
Or via `Makefile`:
```bash
make run
```

### Docker (builds and runs end-to-end)
```bash
docker build -t yubi-amm:latest . && docker run --rm yubi-amm:latest
```

### Artifacts Generated
Running `amm-eval` prints the benchmark summary table to stdout and writes:
- `reports/benchmark_results.json` — machine-readable per-regime metrics
- `reports/benchmark_report.html` — self-contained HTML evaluation dashboard (benchmark table + VPIN/inventory trajectory chart)

---

## Architectural Flow

1. **Exchange (`LimitOrderBook`)**: Maintains price-time priority queues using integer ticks (`tick_size=0.01`) and lots, enforces Cancel-Resting Self-Trade Prevention (`stp_enabled=True`), and tracks exact cash/inventory/fee ledgers.
2. **Observable Adapter (`MarketMakerStrategy`)**: Exposes only `L2Snapshot`, recent trades, own fills, inventory, equity, drawdown, and cancel-to-trade ratio (zero oracle access to latent fundamental prices).
3. **Toxicity Engine (`ToxicityEstimator`)**: Computes EWMA volatility $\hat{\sigma}_t$, normalized OFI, volume-bucketed VPIN, 4-step post-fill adverse markout, and spoof dampening.
4. **Quoting Engine (`AdversarialMarketMaker`)**: Computes spoof-dampened reservation price $r_t$, non-linear inventory-skewed Avellaneda–Stoikov half-spreads, directional asymmetric spread protection, and a VPIN circuit breaker.
5. **Pre-Trade Safety (`RiskGuard`)**: Guarantees $|q_t \pm \text{qty}| \le Q_{\max}$, $\text{bid} < \text{ask}$, price collars, and sticky drawdown kill-switch flattening before orders reach the LOB.
