**Submission Header:** Problem 3 – Adversarial Market-Making Agent  
**Candidate Name:** [Full Name]  
**Institution & Roll Identifier:** [College Name | Roll Number]  
**GitHub Repository Link:** [URL]  
**Target Commit Hash:** [Exact 7-to-40 character SHA]  

## 1. Problem Definition
Market makers earn the bid-ask spread from uninformed flow but lose to adverse selection when informed snipers, momentum sweepers, and spoofers pick off stale quotes ahead of price jumps. We must architect an automated market-making agent that maximizes risk-adjusted spread capture while resisting toxic flow, enforcing strict risk invariants, and generalizing to unseen regimes.

## 2. Solution Approach with Use Case
The workflow executes end-to-end in one command:
1. Initialize a deterministic price-time priority Limit Order Book (`LimitOrderBook`) with integer-tick accounting.
2. Each step, the agent observes only L2 snapshots, trade tape, own fills, and cancel-to-trade ratios—never latent fair value.
3. `ToxicityEstimator` computes EWMA volatility, Order-Flow Imbalance (OFI), Volume-Synchronized Probability of Informed Trading (VPIN), post-fill adverse markout, and spoof dampening.
4. `AdversarialMarketMaker` skews its reservation price, widens spreads asymmetrically against directional toxic flow, and triggers a VPIN circuit breaker during extreme toxicity.
5. `RiskGuard` enforces pre-trade safety before orders reach the LOB.

**Rationale:** Closed-form stochastic control plus microstructure telemetry generalizes zero-shot to out-of-sample regimes, delivers sub-100us latency, and remains mathematically auditable compared to black-box RL.

## 3. User Interface Design
`amm-eval` prints a formatted console benchmark table and generates a self-contained HTML dashboard (`reports/benchmark_report.html`) with tournament tables, invariant status badges, and an HTML5 Canvas chart plotting VPIN spikes alongside inventory trajectories.

## 4. System Architecture & Technical Approach
Prices and sizes use integer ticks (`tick_size=0.01`) and lots to prevent float drift. The LOB uses `OrderedDict` per price level ($O(1)$ FIFO matching and cancellation) with `bisect`-sorted price ladders.

The quoting model blends microprice and mid-price using spoof dampening $\psi = (1 + 0.35\max(0, \text{C2T} - \theta_{\text{spoof}}))^{-1}$, computes a non-linear Avellaneda–Stoikov reservation price $r_t = \hat{m}_t - q_t\gamma_{\text{eff}}\hat{\sigma}_t^2\tau$ ($\gamma_{\text{eff}}=\gamma_0(1+c_{\text{inv}}(q_t/Q_{\max})^2)$), and adds toxicity penalties:
$$\delta_{\text{side}}^* = \delta_{\text{AS}} + c_{\text{tox}}\max(0, T_t - 0.38) + 0.85 \cdot \text{MarkoutLoss}_t + \delta_{\text{asym}}(\text{OFI}_t, T_t)$$
Directional toxicity widens only the threatened side (e.g., ask during toxic buy waves), preserving inventory-unwinding fills.

## 5. Invariants, Concurrency & Edge Conditions
`RiskGuard` and `LimitOrderBook` guarantee:
- **Hard Inventory Bounds:** $|q_t + \text{bid\_qty}| \le Q_{\max}$ and $|q_t - \text{ask\_qty}| \le Q_{\max}$ (`Q_max=40`).
- **Uncrossed Book & Quotes:** Strict `bid_ticks < ask_ticks` pre-trade and post-match.
- **Zero Self-Trades:** Cancel-Resting Self-Trade Prevention (`stp_enabled=True`).
- **Sticky Drawdown Kill-Switch:** Disables risk-increasing quotes at `350` ticks drawdown.
- **Accounting Identity:** $\text{Equity}_t = \text{Cash}_t + q_t m_t - \text{Fees}_t$ verified every step.

`pytest` and `hypothesis` property tests fuzz arbitrary order/cancel sequences, VPIN circuit-breaker halts, and deterministic seed replay.

## 6. Empirical Benchmarks & Performance Metrics
Head-to-head tournament (8 episodes/regime, 1,200 steps/episode, Python 3.12.4, maker rebate `-0.5 bps`, taker fee `2.0 bps`):

| Regime | Agent | Mean PnL | Sharpe | Max DD | Max\|Q\| | p99 | Viol |
|---|---|---:|---:|---:|---:|---:|---:|
| `benign` | `adversarial_mm` | **+1643.2** | **9.13** | **82.3** | 12 | 97.6us | 0 |
| `benign` | `pure_as` / `naive` | +93.4 / +955.0 | 0.37 / 2.16 | 311 / 411 | 13 / 40 | 21 / 16us | 0 |
| `toxic_informed` | `adversarial_mm` | **+158.4** | **1.23** | **100.5** | 7 | 83.2us | 0 |
| `toxic_informed` | `pure_as` / `naive` | -335.4 / -276.7 | -3.49 / -1.02 | 366 / 627 | 8 / 40 | 19 / 13us | 0 |
| `flash_crash` | `adversarial_mm` | **+1.8** | **0.16** | **178.0** | 5 | 73.9us | 0 |
| `spoofing` | `adversarial_mm` | **+426.6** | **2.16** | **145.5** | 7 | 77.7us | 0 |
| `oos_stress_1041` | `adversarial_mm` | **+409.3** | **2.36** | **104.9** | 7 | 68.1us | 0 |

On `oos_stress_1041`, `adversarial_mm` achieved `+0.06` 5-step markout vs `-1.55` (`pure_as_mm`), with `0` invariant violations across 40 episodes (`5.90s` runtime).

## 7. Trade-Off Analysis & Scalability Limits
Pure Python 3.12 with `OrderedDict` trades ~5x loop speed for modularity and `uv` reproducibility, keeping `p99 <= 97.6 us`. At **10x scale** (100k+ msgs/sec or multi-symbol books), Python's GIL, `bisect` price-ladder updates, and per-step `L2Snapshot` allocations bottleneck throughput. **Remediation:** Port `LimitOrderBook` and `ToxicityEstimator` to Rust/PyO3 using ring buffers, B-tree levels, and zero-allocation shared-memory views.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Gemini (Antigravity assistant) for architecture, Hypothesis tests, and calibration diagnostics.
- **Diagnosed Bug & Fix:** Initial benchmarks exposed two flaws: (1) `AvellanedaStoikovBaseline` lacked post-only BBO clamping, allowing inventory-skewed quotes to cross competing orders and pay `2.0 bps` taker fees; (2) `AdversarialMarketMaker` used an overly tight `0.25` toxicity deadband, over-widening in benign flow. Adding BBO clamping (`bid <= best_ask - 1`) and raising the deadband to `0.38` restored fair baseline attribution and boosted benign PnL without sacrificing toxic-flow protection.
