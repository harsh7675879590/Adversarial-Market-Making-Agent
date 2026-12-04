**Submission Header:** Problem 3 – Adversarial Market-Making Agent  
**Candidate Name:** [Full Name]  
**Institution & Roll Identifier:** [College Name | Roll Number]  
**GitHub Repository Link:** [URL]  
**Target Commit Hash:** [Exact 7-to-40 character SHA]  

## 1. Problem Definition
Market makers earn the bid-ask spread from uninformed flow but lose to adverse selection when informed snipers, momentum sweepers, and spoofers pick off stale quotes ahead of price jumps. We must architect an automated market-making agent that maximizes risk-adjusted spread capture while resisting toxic flow, enforcing hard safety invariants, and generalizing to unseen regimes and live feeds.

## 2. Solution Approach with Use Case
The workflow executes end-to-end in one command:
1. Initialize a deterministic FIFO Limit Order Book (`LimitOrderBook`) with integer-tick accounting.
2. Each step, the agent observes only L2 snapshots, trade tape, own fills, and cancel-to-trade ratios—never latent fair value.
3. `ToxicityEstimator` computes EWMA volatility, Order-Flow Imbalance (OFI), Volume-Synchronized Probability of Informed Trading (VPIN), post-fill adverse markout, and spoof dampening.
4. `AdversarialMarketMaker` skews its reservation price, widens spreads asymmetrically against directional toxic flow, and triggers a VPIN circuit breaker under extreme toxicity.
5. `RiskGuard` sanitizes every quote; `TournamentAdapter` + `AgentRunner` isolate live API transport.

**Rationale:** Closed-form stochastic control plus microstructure telemetry generalizes zero-shot to unseen regimes, delivers deterministic sub-millisecond latency, and stays mathematically auditable during live defense.

## 3. User Interface Design
`amm-eval` prints a formatted console tournament table (`mean ± 95% CI`) and outputs a self-contained HTML dashboard (`reports/benchmark_report.html`) with invariant PASS/FAIL badges and an HTML5 Canvas chart of VPIN spikes and inventory trajectories.

## 4. System Architecture & Technical Approach
Prices and sizes use integer ticks (`tick_size=0.01`) and lots to prevent float drift. The LOB uses `OrderedDict` per price level ($O(1)$ FIFO matching and middle cancellation) with `bisect`-sorted price ladders and an $O(\text{own})$ per-agent order index.

The quoting model blends microprice and mid-price using spoof dampening $\psi = (1 + 0.35\max(0, \text{C2T} - \theta_{\text{spoof}}))^{-1}$, computes a non-linear Avellaneda–Stoikov reservation price $r_t = \hat{m}_t - q_t\gamma_{\text{eff}}\hat{\sigma}_t^2\tau$ ($\gamma_{\text{eff}}=\gamma_0(1+c_{\text{inv}}(q_t/Q_{\max})^2)$), and adds toxicity penalties:
$$\delta_{\text{side}}^* = \delta_{\text{AS}} + c_{\text{tox}}\max(0, T_t - 0.38) + 0.85 \cdot \text{MarkoutLoss}_t + \delta_{\text{asym}}(\text{OFI}_t, T_t)$$
Directional toxicity widens only the threatened side, preserving inventory-unwinding fills.

## 5. Invariants, Concurrency & Edge Conditions
`RiskGuard`, `LimitOrderBook`, and `AgentRunner` enforce:
- **Hard Inventory Bounds:** $|q_t + \text{bid\_qty}| \le Q_{\max}$ and $|q_t - \text{ask\_qty}| \le Q_{\max}$ (`Q_max=40`).
- **Safety & Post-Only:** Rejects `NaN`/`inf`/non-positive/fat-finger prices; guarantees `bid < ask` and post-only against BBO.
- **Zero Self-Trades & Zero-Sum:** Cancel-Resting STP (`stp_enabled=True`); $\sum q_i = 0$ and $\sum \text{cash}_i = 0$ across all participants.
- **Fail-Safe Feed & Kill-Switch:** Sticky drawdown halt (`350` ticks); malformed/crossed/stale feeds pull all quotes immediately.

12 `pytest` + `hypothesis` tests fuzz random order streams, `NaN`/`inf` quotes, an adversarial `_EvilStrategy`, bad API feeds, and deterministic replay.

## 6. Empirical Benchmarks & Performance Metrics
Head-to-head tournament on disjoint `EVAL_BASE_SEED=1000` (8 episodes/regime, 1,200 steps/episode, Python 3.12.4, maker rebate `-0.5 bps`, taker fee `2.0 bps`; `benchmarks/tune.py` uses `TUNE_SEEDS 0..5` only):

| Regime | Agent | Mean PnL ± 95% CI | Step Sharpe | Max DD | Max\|Q\| | p99 | Viol |
|---|---|---:|---:|---:|---:|---:|---:|
| `benign` | `adversarial_mm` | **+1467.6±624.3** | **8.03** | **105.3** | 13 | 164.5us | 0 |
| `benign` | `pure_as` / `naive` | +78.0 / +614.6 | -0.11 / 1.03 | 375 / 685 | 14 / 40 | 43 / 31us | 0 |
| `toxic_informed` | `adversarial_mm` | **+256.6±170.1** | **1.39** | **127.7** | 7 | 194.8us | 0 |
| `toxic_informed` | `pure_as` / `naive` | -331.5 / -409.4 | -3.70 / -0.79 | 363 / 861 | 7 / 40 | 53 / 38us | 0 |
| `flash_crash` | `adversarial_mm` | **+84.9±150.6** | **0.23** | **139.3** | 8 | 452.4us | 0 |
| `spoofing` | `adversarial_mm` | **+568.2±204.7** | **2.74** | **142.2** | 10 | 152.9us | 0 |
| `oos_stress_1999` | `adversarial_mm` | **+285.1±111.6** | **1.68** | **122.0** | 8 | 155.3us | 0 |

Across all 40 evaluation episodes (`17.59s`), `adversarial_mm` incurred `0` invariant violations and outperformed baselines in `toxic_informed`, `flash_crash`, `benign`, and unseen `oos_stress_1999`.

## 7. Trade-Off Analysis & Scalability Limits
Pure Python 3.12 with `OrderedDict` trades ~5x loop speed for modularity and `uv` reproducibility. At **10x scale** (100k+ msgs/sec), Python's GIL, `bisect` updates, and per-step `L2Snapshot` allocations bottleneck throughput. **Remediation:** Port `LimitOrderBook` and `ToxicityEstimator` to Rust/PyO3 with ring buffers and zero-allocation shared-memory views.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Gemini (Antigravity) for architecture, Hypothesis tests, and calibration diagnostics.
- **Diagnosed Bugs & Fixes:** (1) `AvellanedaStoikovBaseline` lacked post-only BBO clamping, crossing quotes and paying `2.0 bps` taker fees; fixed via BBO clamping. (2) `evaluate_suite` used `hash(regime.name)` for seed salting, which varies across runs via `PYTHONHASHSEED`; fixed with `zlib.crc32`. (3) `RiskGuard` needed `NaN`/`inf` sanitization and `AgentRunner` recovery assertions, added and verified.
