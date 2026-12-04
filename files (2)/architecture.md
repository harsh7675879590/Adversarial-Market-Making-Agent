# Architecture

## 1. Component view
```
                        ┌──────────────────────────── sim.py (Market, run_episode) ────────────────────────────┐
 seeded RNGs ──► price  │                                                                                       │
 (price stream, v_t)    │  participants (flow.py)             contestants                                       │
                        │  ├ NoiseTrader   (IOC market)       ┌────────────────────────────────────────────┐   │
                        │  ├ InformedTrader(sees v_t, toxic)  │ strategy.quote(obs) ─► risk.RiskGuard.apply │   │
                        │  ├ MomentumTrader                   └────────────────────────┬───────────────────┘   │
                        │  └ RivalMM x2 (lagged fixed spread)                          │ submit                │
                        │            │  orders                                          ▼                       │
                        │            └────────────► book.OrderBook (price-time, STP) ──► fills ──► ledger.Ledger│
                        └───────────────────────────────────────────────────────────────────────────────┬──────┘
                                                                                                         ▼
                                                                                      metrics.py ► bench.py ► results/
 adapter.py:  real tournament API ◄─► AgentRunner (validate feed ► strategy ► RiskGuard ► send_quotes)
```

## 2. Modules
| Module | Responsibility | Key property |
|---|---|---|
| `types.py` | `Side, Order, Fill, Quotes, Observation` | integer ticks/lots; immutable fills/quotes |
| `book.py` | limit order book | price-time priority, IOC, cancel, self-trade prevention, `check_invariants()` |
| `ledger.py` | double-entry cash/inventory | every fill touches exactly two owners ⇒ zero-sum |
| `flow.py` | simulated participants | all randomness via the market's seeded RNG |
| `strategy.py` | `AvellanedaMM` (configurable defence), `FixedSpreadMM` | sees only public data (`Observation`) |
| `risk.py` | `RiskGuard` | strategy-independent safety layer |
| `sim.py` | market, scenarios, head-to-head runner | separate RNG stream for price ⇒ identical price path per seed |
| `metrics.py` | PnL, Sharpe, drawdown, markout, latency | `mean_ci95` for seed aggregation |
| `bench.py` | solo + tournament benchmarks | tune seeds ≠ eval seeds (asserted) |
| `adapter.py` | boundary to the unknown tournament API | strict parsing, fail-safe pull on bad data |

## 3. Per-tick data flow (contestant)
1. `cancel_all(owner)` — we always re-quote from a clean slate (no stale resting risk, own orders never pollute the observation).
2. `Observation`: best bid/ask + sizes, public tape for the step, own fills, inventory, cash.
3. `strategy.quote(obs)`: update σ² (EWMA of mid changes) → flow EWMA → markouts → toxicity → fair value → reservation price → half-spread → size.
4. `RiskGuard.apply(...)`: halt check → size clipping → price validation → band → post-only → no self-cross.
5. Submit bid/ask (GTC). Fills happen during the *next* tick's participant phase.

## 4. Why adverse selection exists in this simulator
`InformedTrader` knows the true value `v_t`, which moves *before* participants act. Quotes derived from the (lagged) book are stale by construction; the informed trader lifts/hits them only when `v_t` is ≥ `edge` ticks through the quote. Markout (price move after our fill, signed against us) therefore measures toxicity directly.

## 5. Invariant → enforcement → test map
| Invariant | Enforced by | Verified by |
|---|---|---|
| Book never crossed, index consistent | `OrderBook.submit` + `check_invariants` | `test_random_ops_preserve_invariants` (Hypothesis, 300 sequences), `check=True` runs |
| No double fills / over-fills | fill qty = min(taker rem., maker rem.) | same Hypothesis test (per-order fill ≤ placed) |
| Cash & inventory zero-sum | `Ledger.apply` | `test_invariants_under_every_scenario` (12 runs) |
| \|inventory\| ≤ cap | `RiskGuard` size clipping | `test_guard_always_outputs_safe_quotes`, tight-cap toxic stress, evil strategy |
| bid < ask, post-only, finite prices | `RiskGuard` | Hypothesis test incl. NaN/inf/negative |
| Kill switch | drawdown check, latching | `test_kill_switch_*` |
| Determinism | seeded RNG only, no wall-clock in logic | `test_determinism_same_seed_bit_identical` (SHA-256 of equity curves) |
| Bad feed ⇒ no orders | `parse_observation` + `AgentRunner` | `test_adapter.py` |

## 6. Complexity and scaling
- New price level O(log P); best price amortised O(1); match O(fills).
- `cancel_all(owner)` and `snapshot` are O(open orders)/O(L log L) — fine at ~10 resting orders, the first bottleneck at 10×.
- Remediation at 10×: per-owner order index, sorted-container levels, vectorised or compiled (Rust/C++) matching core, multi-process seeds for benchmarks (embarrassingly parallel).
