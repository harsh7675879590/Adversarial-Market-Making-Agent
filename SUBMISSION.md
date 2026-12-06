- **Submission Header:** Problem 3 – Adversarial Market-Making Agent
- **Candidate Name:** Harshit Gupta
- **Institution & Roll Identifier:** VIT Bhopal University | 23BAI10803
- **GitHub Repository Link:** https://github.com/harsh7675879590/Adversarial-Market-Making-Agent
- **Target Commit Hash:** 9bc75704775dfa7ed80b9c7f92ad8b58d88b5203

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
Prices and sizes use integer ticks (`0.01`) and lots to prevent float drift. The LOB uses `OrderedDict` levels (`O(1)` FIFO matching/cancel), `bisect` price ladders, and an `O(own)` order index.

The strategy dampens microprice toward mid, computes a non-linear Avellaneda–Stoikov reservation price `r_t`, and widens spreads asymmetrically against toxic flow:

```text
ψ       = 1 / (1 + 0.35*max(0, C2T - θ_spoof))
γ_eff   = γ_0 * (1 + c_inv*(q_t/Q_max)^2)
r_t     = m_hat - q_t*γ_eff*σ_t^2*τ
δ_side* = δ_AS + c_tox*max(0, T_t-0.38) + 0.85*MarkoutLoss_t + δ_asym(OFI_t, T_t)
```

Directional toxicity widens only the threatened side, keeping the unwinding side competitive.

## 5. Invariants, Concurrency & Edge Conditions
`RiskGuard`, `LimitOrderBook`, and `AgentRunner` enforce:
- **Inventory Caps:** `|q_t + bid_qty| <= Q_max` and `|q_t - ask_qty| <= Q_max` (`Q_max=40`).
- **Quote Safety:** Drops `NaN`/`inf`/bool/fat-finger values; enforces `bid < ask` and post-only bounds.
- **Zero Self-Trades & Zero-Sum:** Cancel-resting STP (`stp_enabled=True`); total inventory (`∑q_i=0`) and cash (`∑cash_i=0`) conserve across participants.
- **Fail-Safe Feed & Kill-Switch:** Sticky drawdown halt (`350` ticks); malformed, crossed, or stale feeds pull all quotes.

35 `pytest` and `hypothesis` tests verify random order streams, `NaN`/`inf` fuzzing, `_EvilStrategy` containment, bad API feeds, independent math, concurrency, XSS escaping, and deterministic replay.

## 6. Empirical Benchmarks & Performance Metrics
Head-to-head tournament on disjoint `EVAL_BASE_SEED=1000` (8 episodes/regime, 1,200 steps/episode, Python 3.12.4, maker rebate `-0.5 bps`, taker fee `2.0 bps`; `benchmarks/tune.py` uses `TUNE_SEEDS 0..5` only):

| Regime | Agent | Mean PnL ± 95% CI | Step Sharpe | Max DD | Max\|Q\| | p99 | Viol |
|---|---|---:|---:|---:|---:|---:|---:|
| `benign` | `adversarial_mm` | **+1467.6±753.2** | **8.05** | **105.3** | 13 | 75.1us | 0 |
| `benign` | `pure_as` / `naive` | +78.0 / +615.6 | -0.10 / 1.03 | 375 / 685 | 14 / 40 | 20.5 / 15.1us | 0 |
| `toxic_informed` | `adversarial_mm` | **+169.4±102.2** | **0.86** | **157.0** | 7 | 62.8us | 0 |
| `toxic_informed` | `pure_as` / `naive` | -339.2 / -275.8 | -3.56 / -0.63 | 363 / 730 | 7 / 40 | 17.0 / 11.3us | 0 |
| `flash_crash` | `adversarial_mm` | **+186.5±169.3** | **1.20** | **97.6** | 8 | 67.3us | 0 |
| `spoofing` | `adversarial_mm` | **+543.1±240.1** | **2.65** | **142.2** | 10 | 141.5us | 0 |
| `oos_stress_1999` | `adversarial_mm` | **+330.0±119.8** | **1.98** | **117.0** | 8 | 58.3us | 0 |

Across 40 episodes (`6.48s`), `adversarial_mm` logged `0` invariant violations. Under `spoofing`, `naive_mm` took higher variance (`+1218.0±1295.7`, DD `458.4`), while `adversarial_mm` led on Sharpe (`2.65` vs `2.17`).

## 7. Trade-Off Analysis & Scalability Limits
Pure Python 3.12 trades ~5x speed for modularity and `uv` reproducibility. At **10x scale** (100k+ msgs/sec), the GIL, `bisect` updates, and per-step `L2Snapshot` allocations bottleneck throughput. **Remediation:** Port `LimitOrderBook` and `ToxicityEstimator` to Rust/PyO3 with ring buffers and zero-copy views.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Gemini (coding assistant) consulted for review suggestions and edge-case brainstorming while I authored and validated the engine, risk guard, and benchmarks.
- **Catch & Fix:** A suggested `AvellanedaStoikovBaseline` draft omitted post-only BBO clamping, allowing skewed quotes to cross resting orders and pay `2.0 bps` taker fees. I traced the drag in PnL attribution and added BBO clamping in `strategy.py` and `RiskGuard`.
