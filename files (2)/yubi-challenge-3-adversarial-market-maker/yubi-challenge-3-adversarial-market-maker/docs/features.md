# Features

Legend: ✅ implemented and tested · 🔧 implemented, needs the real API · 🗺 roadmap

## Exchange simulator
- ✅ Limit order book: price-time priority, partial fills, IOC, cancel, cancel-all
- ✅ Self-trade prevention (resting order cancelled)
- ✅ Double-entry ledger; zero-sum check over all participants
- ✅ Deterministic seeded runs; separate price RNG; bit-identical replays
- ✅ Four scenarios: `mixed`, `calm`, `toxic`, `volatile`
- ✅ Participants: noise, informed (toxic), momentum, two rival market makers
- ✅ Head-to-head mode: any number of strategies in one market

## Strategies
- ✅ `FixedSpreadMM` baseline
- ✅ `AvellanedaMM` with inventory skew, volatility-scaled spread, microprice + flow-adjusted fair value
- ✅ Adverse-selection defence: markout toxicity → widen → shrink → pull → cooldown → auto-resume
- ✅ Config object (`MMConfig`) for every parameter; `defense` toggle for ablations

## Safety
- ✅ Hard inventory cap by size clipping
- ✅ Max order size, price band, finite/positive price checks
- ✅ Post-only and never self-crossed quotes
- ✅ Drawdown kill switch (latching)
- ✅ Corrections counted (`corrected_quotes`) for auditability
- ✅ Fail-safe feed handling: malformed, crossed, missing, stale data ⇒ quotes pulled

## Evaluation
- ✅ PnL, Sharpe, max drawdown, inventory stats, fill count, markout, toxic-lot fraction
- ✅ Decision latency p50/p99 (measured around strategy + guard)
- ✅ 95 % confidence intervals across seeds
- ✅ Tune seeds vs eval seeds separation (asserted in code)
- ✅ Grid search (`benchmarks/tune.py`)

## Engineering
- ✅ 36 automated tests (unit, edge-case, Hypothesis property tests, adversarial-strategy test)
- ✅ Pinned `requirements.txt`, pinned Docker base image, `make run` in ≈ 20 s
- ✅ GitHub Actions CI (tests + demo)
- 🔧 `TournamentAdapter` for the real API (interface + fake-adapter tests done)

## Roadmap (only if time allows)
- 🗺 Per-side / per-counterparty toxicity; queue-position-aware quoting (do not cancel every tick)
- 🗺 Learned toxicity classifier on order-flow features, trained on simulator logs
- 🗺 Fee/rebate and latency models; multiple assets with cross-inventory risk
- 🗺 Per-owner order index + compiled matching core for 10× scale
