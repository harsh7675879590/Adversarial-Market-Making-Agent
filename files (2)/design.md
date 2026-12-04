# Design

## 1. Goals and non-goals
**Goals:** profitable quoting; provable safety; reproducibility; honest evaluation on unseen data; easy swap to the real tournament API.
**Non-goals:** ML/RL training (no data/interface available), multi-asset, latency modelling, fee/rebate modelling, a GUI.

## 2. Key design decisions
| Decision | Rationale | Cost / alternative |
|---|---|---|
| Integer ticks and lots | no float drift in accounting; exact zero-sum checks | conversion needed at the API edge |
| Pure stdlib runtime | trivial pinning, fast container build, deterministic | no NumPy vectorisation (not needed at this scale) |
| `RiskGuard` separate from strategy | limits hold even if the strategy is buggy or adversarially wrong (tested with an "evil" strategy) | one extra copy per tick (~µs) |
| Cancel-all then re-quote each tick | no stale risk, own orders never contaminate observations | order-queue priority is lost every tick (a real exchange would reward resting longer) |
| `Observation` hides the fundamental value | prevents accidental information leakage into the strategy | none |
| Separate RNG stream for price | every contestant sees the identical price path per seed ⇒ paired comparisons | |
| Markout-based toxicity | measures actual damage after fills; needs no counterparty identity | lags by `markout_horizon` ticks |
| Scenario suite + disjoint tune/eval seeds | guards against over-fitting (a disqualification criterion) | tuning is coarse (grid on 6 seeds) |

## 3. Strategy design (Avellaneda–Stoikov + defence)
```
fair  = microprice + λ · EWMA(signed aggressor volume)
r     = fair − q · γ · σ² · τ                         # inventory skew: long ⇒ lower both quotes
half  = max(h_min, ½(γσ²τ + (2/γ) ln(1+γ/k))) + β·tox
tox   = max(0, −EWMA(markout)) / scale                # markout = side·(mid_{t+H} − fill price)
bid = ⌊r − half⌋, ask = ⌈r + half⌉, size = base · max(0, 1 − tox/pull)
tox ≥ pull  ⇒  no quotes for `cooldown` ticks
```
Why it should work: noise flow pays the spread; informed flow produces negative markouts; widening/shrinking/pulling raises the price of being picked off and reduces exposure while it lasts. Toxicity decays when no fills arrive, so the agent resumes.

## 4. What the results say (30 unseen seeds)
- Defence helps in the volatile scenario (+26 % PnL, lower drawdown). Elsewhere it is statistically neutral.
- Head-to-head, the naive variant wins most runs: when the defended agent widens or pulls, it hands volume to the competitor. Defence trades PnL for safety; whether that is right depends on the tournament's scoring rule (raw PnL vs risk-adjusted) — **ask the coordinator**.
- Fixed spread posts strong raw PnL but pins inventory at the cap and has 3–5× the drawdown.

## 5. Known limitations (state these in the defence)
1. Synthetic flow; real participants adapt to us. 2. Single instrument, zero fees, zero latency. 3. Toxicity is global, not per-side or per-counterparty. 4. Parameters tuned on a small seed set. 5. Kill switch is permanent for an episode.

## 6. Interface design (CLI)
`python -m mm.cli demo` prints, per scenario, a table: PnL ± 95 % CI, Sharpe, max drawdown, max |inventory|, mean markout, toxic-lot fraction, decision latency p50/p99; then the head-to-head table. Results are also saved as Markdown/JSON under `results/`.
