**Submission Header:** Problem 3 – Adversarial Market-Making Agent  
**Candidate Name:** Harshit Gupta  
**Institution & Roll Identifier:** VIT Bhopal University | 23BAI10803
**GitHub Repository Link:** https://github.com/harsh7675879590/Adversarial-Market-Making-Agent  
**Target Commit Hash:** [Exact 7-to-40 character SHA]  

## 1. Problem Definition
A market maker earns the spread from uninformed order flow but loses to adverse selection when informed snipers, momentum sweepers, and spoofers pick off stale quotes ahead of price moves. The goal is an automated quoting engine that maintains risk-adjusted profitability under toxic flow, enforces hard safety invariants, and generalizes to unseen market regimes.

## 2. Solution Approach with Use Case
Execution runs end-to-end in one command:
1. Build a deterministic FIFO `LimitOrderBook` using integer ticks and lots.
2. Each step, the strategy reads only public L2 snapshots, trade tape, own fills, and cancel-to-trade ratio—never latent fair value.
3. `ToxicityEstimator` tracks EWMA volatility, L1+trade OFI, volume-bucketed VPIN, 4-step post-fill markout, and spoof dampening.
4. `AdversarialMarketMaker` skews quotes via Avellaneda–Stoikov, widens spreads asymmetrically against directional toxic pressure, and trips a VPIN circuit breaker under extreme imbalance.
5. `RiskGuard` sanitizes every quote; `TournamentAdapter` and `AgentRunner` isolate live API transport.

**Trade-off:** Closed-form stochastic control with microstructure signals generalizes zero-shot to unseen regimes, runs in sub-millisecond Python, and remains transparent to audit in live defense compared to black-box RL.

## 3. User Interface Design
`amm-eval` prints a formatted console table (`mean ± 95% CI`) and writes a minimal fintech dashboard (`reports/benchmark_report.html`) with KPI cards, computed key findings, regime filters, JSON export, and dual VPIN/inventory plots.

## 4. System Architecture & Technical Approach
Prices and quantities use integer ticks (`0.01`) and lots to eliminate float drift. The LOB uses `OrderedDict` price levels ($O(1)$ FIFO matching and cancellation), `bisect`-sorted price ladders, and an $O(\text{own})$ per-agent order index.

The strategy dampens microprice toward mid via $\psi = (1 + 0.35\max(0, \text{C2T} - \theta_{\text{spoof}}))^{-1}$, computes a non-linear Avellaneda–Stoikov reservation price $r_t = \hat{m}_t - q_t\gamma_{\text{eff}}\hat{\sigma}_t^2\tau$ ($\gamma_{\text{eff}}=\gamma_0(1+c_{\text{inv}}(q_t/Q_{\max})^2)$), and adds toxicity and markout penalties:
$$\delta_{\text{side}}^* = \delta_{\text{AS}} + c_{\text{tox}}\max(0, T_t - 0.38) + 0.85 \cdot \text{MarkoutLoss}_t + \delta_{\text{asym}}(\text{OFI}_t, T_t)$$
Directional toxicity widens only the threatened side, keeping the inventory-unwinding side competitive.

## 5. Invariants, Concurrency & Edge Conditions
`RiskGuard`, `LimitOrderBook`, and `AgentRunner` enforce:
- **Inventory Caps:** $|q_t + \text{bid\_qty}| \le Q_{\max}$ and $|q_t - \text{ask\_qty}| \le Q_{\max}$ (`Q_max=40`).
- **Quote Safety:** Drops `NaN`/`inf`/bool/fat-finger values; enforces `bid < ask` and post-only touch bounds.
- **Zero Self-Trades & Zero-Sum:** Cancel-resting STP (`stp_enabled=True`); $\sum q_i = 0$ and $\sum \text{cash}_i = 0$ across all participants.
- **Fail-Safe Feed & Kill-Switch:** Sticky drawdown halt (`350` ticks); malformed, crossed, or stale feeds pull all quotes immediately.

30 `pytest` and `hypothesis` tests cover random order streams, `NaN`/`inf` fuzzing, `_EvilStrategy` containment, bad API feeds, independent math verification, concurrency, XSS escaping, and deterministic replay.

## 6. Empirical Benchmarks & Performance Metrics
Head-to-head tournament on disjoint `EVAL_BASE_SEED=1000` (8 episodes/regime, 1,200 steps/episode, Python 3.12.4, maker rebate `-0.5 bps`, taker fee `2.0 bps`; `benchmarks/tune.py` uses `TUNE_SEEDS 0..5` only):

| Regime | Agent | Mean PnL ± 95% CI | Step Sharpe | Max DD | Max\|Q\| | p99 | Viol |
|---|---|---:|---:|---:|---:|---:|---:|
| `benign` | `adversarial_mm` | **+1467.6±753.2** | **8.05** | **105.3** | 13 | 81.0us | 0 |
| `benign` | `pure_as` / `naive` | +78.0 / +615.6 | -0.10 / 1.03 | 375 / 685 | 14 / 40 | 24 / 17us | 0 |
| `toxic_informed` | `adversarial_mm` | **+169.4±102.2** | **0.86** | **156.7** | 7 | 77.0us | 0 |
| `toxic_informed` | `pure_as` / `naive` | -339.2 / -275.8 | -3.56 / -0.63 | 363 / 730 | 7 / 40 | 21 / 14us | 0 |
| `flash_crash` | `adversarial_mm` | **+186.5±169.3** | **1.18** | **97.6** | 8 | 57.8us | 0 |
| `spoofing` | `adversarial_mm` | **+543.1±240.1** | **2.65** | **142.2** | 10 | 81.0us | 0 |
| `oos_stress_1999` | `adversarial_mm` | **+330.0±119.8** | **1.97** | **117.0** | 8 | 69.5us | 0 |

Across 40 episodes (`5.99s`), `adversarial_mm` logged `0` invariant violations. Under `spoofing`, `naive_mm` took higher variance (`+1218.0±1295.7`, DD `458.4`), while `adversarial_mm` led on Sharpe (`2.65` vs `2.17`).

## 7. Trade-Off Analysis & Scalability Limits
Pure Python 3.12 trades ~5x speed for modularity and `uv` reproducibility. At **10x scale** (100k+ msgs/sec), the GIL, `bisect` updates, and per-step `L2Snapshot` allocations bottleneck throughput. **Remediation:** Port `LimitOrderBook` and `ToxicityEstimator` to Rust/PyO3 with ring buffers and zero-copy views.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Gemini (Antigravity) for architecture, Hypothesis tests, and security/calibration review.
- **Diagnosed Bugs & Fixes:** (1) `AvellanedaStoikovBaseline` lacked post-only BBO clamping, crossing quotes and paying `2.0 bps` taker fees; fixed via clamping. (2) `evaluate_suite` used `hash(regime.name)` for seed salting, breaking cross-run determinism via `PYTHONHASHSEED`; fixed with `zlib.crc32`. (3) `_ingest_vpin_trade` looped per bucket ($O(\text{qty})$ CPU-DoS); replaced with $O(1)$ math.
