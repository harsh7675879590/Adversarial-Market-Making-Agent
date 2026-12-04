# Problem 3 – Adversarial Market-Making Agent

**Candidate Name:** [Full Name]
**Institution & Roll Identifier:** [College Name | Roll Number]
**GitHub Repository Link:** [URL]
**Target Commit Hash:** [SHA]

## 1. Problem Definition
Quote a two-sided market profitably while avoiding adverse selection: informed traders hit stale quotes, so every fill from them is a loss. The agent must stay inside hard risk limits, generalise to unseen regimes and opponents, and survive bad data.

## 2. Solution Approach
1. Each tick the agent cancels its quotes, observes the public book/tape and its own fills.
2. It estimates fair value, volatility and toxicity, then emits a two-sided quote.
3. An independent risk guard clips/rejects that quote before it reaches the exchange.
4. Fills update inventory; post-fill price moves (markouts) feed the toxicity estimate.

Trade-offs: the defence gives up volume to avoid being picked off, so it lowers PnL in benign markets and wins only in volatile ones; safety lives in a separate layer so a strategy bug cannot breach limits; standard library only (no ML) for determinism and speed.

## 3. User Interface
CLI: `make run` prints per-scenario leaderboards and a head-to-head tournament.

## 4. Architecture & Technical Approach
Exchange simulator → participants (noise, informed, momentum, two rival MMs) → contestants (strategy + `RiskGuard`) → ledger/metrics. Prices are integer ticks, sizes integer lots.

Avellaneda–Stoikov: reservation `r = fair − q·γσ²τ`, half-spread `½(γσ²τ + (2/γ)ln(1+γ/k)) + β·tox`. Fair = microprice + λ·EWMA(signed aggressor flow). `tox = max(0, −EWMA markout)`; high tox widens, shrinks size, then pulls quotes for a cooldown. Order book: price-time priority via dict-of-deques plus lazy-deletion heaps (O(log P) per new level, O(1) best price).

## 5. Invariants & Edge Conditions
- |inventory| ≤ cap always (sizes clipped to remaining capacity).
- Own bid < ask, post-only, finite positive prices, price band, size cap, drawdown kill-switch.
- Zero double-fills; cash and inventory are zero-sum across all participants; same seed gives bit-identical output.
- Tested: random order sequences (Hypothesis), NaN/inf/negative/crossed quotes, an adversarial "evil" strategy, empty/one-sided/stale books, malformed or crossed feed, tight caps under toxic flow, self-trade prevention. 36 tests pass.

## 6. Benchmarks
Environment: Python 3.12.3, x86_64, 30 unseen seeds (1000–1029), 3000 steps/run. Parameters tuned only on seeds 0–5. PnL in tick·lots, mean ± 95% CI.

| Scenario | Strategy | PnL | Sharpe | Max DD |
|---|---|---|---|---|
| volatile | fixed spread | 2862 ± 590 | 2.50 | 898 |
| volatile | A-S naive | 1062 ± 123 | 3.79 | 190 |
| volatile | A-S defended | 1342 ± 110 | 4.86 | 183 |
| toxic | fixed spread | 2779 ± 382 | 3.41 | 599 |
| toxic | A-S naive | 2579 ± 99 | 10.85 | 120 |
| toxic | A-S defended | 2629 ± 91 | 11.08 | 124 |

Calm and mixed: defended ≈ naive (3957 and 3439). Fixed spread earns similar or higher raw PnL in some scenarios but pins inventory at the cap and has 3–5× the drawdown. Head-to-head (mixed): naive won 26 of 30 runs, defended 4, fixed 0. Decision latency (defended): p50 ≈ 12 µs, p99 ≈ 38 µs.

Honest reading: the defence helps materially only in volatile markets (+26% PnL); in the toxic scenario the gain is within the CI; head-to-head it loses market share to the naive variant.

## 7. Trade-Offs & Scalability
Python simulation costs ≈ 0.2 s per 3000-step episode. At 10× (more agents, deeper book, more contestants), bottlenecks are the per-step `cancel_all` scan (O(open orders)) and `snapshot` sorting. Fix: per-owner order index, sorted-level structure, and a Rust/C++ matching core. Model limits: synthetic flow, one asset, no latency or fees.

## 8. AI Assistance Audit Log
Tools: Claude (Anthropic) generated the initial codebase, tests and docs; I [describe your own review, edits and verification here].
- **Bug 1:** Staleness was counted in calls, not time. A test with a long data gap exposed it; fixed by comparing timestamps.
- **Bug 2:** The first defence barely triggered (defended ≈ naive). Instrumenting toxicity showed only ~5% of fills were against informed flow; the harsher toxic scenario and a grid search on tuning seeds fixed the parameters.
- **Bug 3:** The generated simulator drew price and agent randomness from one RNG, so strategies saw different price paths per seed. Caught in review; separate streams now give every contestant the same path.
