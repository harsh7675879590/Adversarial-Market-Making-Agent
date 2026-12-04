# yubi-challenge-3-adversarial-market-maker

Adversarial market-making agent + deterministic exchange simulator for **Yubi Engineering Campus Challenge – Problem 3**.
Pure Python standard library at runtime; `pytest` + `hypothesis` for tests (all pinned).

## One-command run (≈ 20 s)
```bash
make run          # docker build + run: prices 3 strategies x 4 scenarios x 10 unseen seeds + head-to-head
make test         # full test suite inside the container (36 tests)
```
Without Docker: `make run-local` / `make test-local` (needs Python 3.12 and `pip install -r requirements.txt` for tests).
Full benchmark used in SUBMISSION.md: `make bench` (≈ 70 s).

## Execution flow (one tick)
```
price moves -> participants act (noise / informed / momentum / rival MMs)
            -> each contestant: cancel quotes -> observe -> strategy.quote() -> RiskGuard.apply() -> submit
            -> ledger + metrics update
```

## Layout
```
src/mm/   book.py ledger.py types.py flow.py strategy.py risk.py sim.py metrics.py bench.py adapter.py cli.py
tests/    order book, risk guard, strategy, simulation invariants, adapter
benchmarks/  run_benchmarks.py (wrapper), tune.py (grid search on tuning seeds only)
results/  benchmark.md / benchmark.json / tuning.txt   (generated, committed for reference)
docs/     implementation.md  architecture.md  design.md  features.md  skill.md
```

## Headline results (30 unseen seeds, 3000 steps; details in SUBMISSION.md and results/benchmark.md)
- Inventory cap, zero-sum accounting, no double fills and determinism hold in every test and every benchmark run.
- Defended Avellaneda–Stoikov agent: +26 % PnL vs the naive variant in the volatile scenario; neutral in calm/mixed/toxic.
- Head-to-head (mixed): the *naive* A-S variant wins more often than the defended one. See trade-off discussion in docs/design.md.

## Connecting to the real tournament
The PDF gives no API. Implement `mm.adapter.TournamentAdapter` (`poll()` + `send_quotes()`), wrap with `AgentRunner`.
Strategy and risk code do not change. See docs/implementation.md §7.
