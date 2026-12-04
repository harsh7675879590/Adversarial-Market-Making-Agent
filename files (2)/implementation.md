# Implementation Guide — Problem 3: Adversarial Market-Making Agent

Status: **built, tested (36 passing), benchmarked.** Remaining work is yours: fill the placeholders, connect the real API if provided, rerun benchmarks on your machine, write your own AI-audit notes, and submit before the deadline.

## 0. Do first (blocking unknowns)
Ask your coordinator today (the PDF is silent on all of these):
1. Tournament interface: REST, WebSocket, or a class to subclass? Language restrictions?
2. Data you receive: full depth or top-of-book? Tick-by-tick or snapshots? Do you see counterparties?
3. Tick size, fees/rebates, position limits, order-rate limits.
4. **Scoring rule**: raw PnL, Sharpe, inventory penalty? This decides `defense=True` vs `False` (see §6).
5. Exact deadline date/time (the PDF says only "Sunday, 5:00 PM IST").

## 1. Repository
```
yubi-challenge-3-adversarial-market-maker/
├── README.md  SUBMISSION.md  Dockerfile  Makefile  requirements.txt  pyproject.toml
├── src/mm/      types book ledger flow strategy risk sim metrics bench adapter cli
├── tests/       test_book test_risk test_strategy test_sim test_adapter
├── benchmarks/  run_benchmarks.py  tune.py
├── results/     benchmark.md benchmark.json tuning.txt
├── docs/        implementation architecture design features skill
└── .github/workflows/ci.yml
```
Required by the PDF: `README.md`, `SUBMISSION.md`, `Dockerfile`, `src/`, `tests/` — all present.

## 2. Setup and verification (10 minutes)
```bash
git init && git add -A && git commit -m "initial"
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make test-local        # expect: 36 passed
make run-local         # expect: ~20 s, leaderboard tables
make run               # Docker path (I could not test Docker in my environment — you must)
```
Fresh-clone check (mandatory): clone the repo into a new folder on a clean machine/CI and run `make run`.

## 3. Build order (what was built and why in this order)
| Step | Module | Gate before moving on |
|---|---|---|
| 1 | `types.py`, `book.py`, `ledger.py` | Hypothesis test: random op sequences never cross the book, never over-fill, ledger zero-sum |
| 2 | `flow.py`, `sim.py` | determinism test; invariants hold in all 4 scenarios |
| 3 | `strategy.FixedSpreadMM` | baseline numbers recorded |
| 4 | `strategy.AvellanedaMM` | inventory-skew and spread unit tests |
| 5 | `risk.RiskGuard` | Hypothesis safety test + evil-strategy test |
| 6 | toxicity defence + `tune.py` | defence measurably changes behaviour on tune seeds (it initially did not — see audit log) |
| 7 | `metrics.py`, `bench.py` | disjoint tune/eval seeds asserted |
| 8 | `adapter.py` | fake-adapter tests incl. malformed feed |
| 9 | Docker, Makefile, CI, docs | clean-room run < 3 min |

## 4. Reproducing the numbers
```bash
make bench   # 30 eval seeds x 4 scenarios x 3 strategies + tournament; ~70 s; writes results/benchmark.md
```
Your times and CPU will differ; replace the numbers and environment line in SUBMISSION.md §6 with *your* run. Never quote numbers you did not regenerate.

## 5. Training / tuning protocol
- There is no ML model; "training" = parameter fitting of `MMConfig` via grid search on **tuning seeds 0–5** (`benchmarks/tune.py`, output in `results/tuning.txt`).
- Reporting uses **evaluation seeds 1000+**, never used for tuning.
- Ablation: `defense=False` isolates the adverse-selection logic's contribution.
- If you want an actual learned component: train a toxicity classifier (logistic regression on signed flow, spread, imbalance → "next fill has negative markout") on simulator logs from tune seeds, evaluate on eval seeds. Only do this if time remains; the current design is deliberately interpretable for the live defence.

## 6. Choosing the agent to submit
Measured (30 unseen seeds): defended A-S wins on risk-adjusted metrics and volatile markets; naive A-S wins head-to-head on raw PnL in the `mixed` scenario (26 of 30 runs); fixed spread is dominated on risk.
- Score = raw PnL in a competitive tournament → try `make_naive()` or a smaller `tox_beta`/larger `pull_threshold`.
- Score = Sharpe / drawdown / inventory-penalised → keep `make_defended()`.
Re-run `tune.py` with the scoring rule as the objective once you know it. Do not tune on eval seeds.

## 7. Connecting the real tournament API
```python
from mm.adapter import TournamentAdapter, AgentRunner
from mm.strategy import make_defended

class MyAdapter(TournamentAdapter):
    def poll(self):          # translate their message into the raw dict documented in adapter.py
        ...
    def send_quotes(self, q): # cancel/replace our orders; all-None Quotes => cancel everything
        ...

runner = AgentRunner(MyAdapter(), make_defended())
while True:
    runner.step()
```
Checklist: convert their price units to integer ticks; map their fill messages to `Fill`; set `RiskLimits` to their position limits; respect their rate limit (one cancel/replace per tick already); keep `parse_observation` strict.

## 8. Fill in before submitting
- `SUBMISSION.md`: name, college | roll, repo URL, commit SHA, your own words in §8 (what you reviewed, changed, verified). Keep ≤ 800 words (`wc -w SUBMISSION.md`; currently ~700).
- AI audit log: the three bugs listed are real events from building this with Claude. Add anything you personally found; reviewers will ask you to explain each.

## 9. Timeline (≈ 2 days)
| When | Task |
|---|---|
| Now | Ask the §0 questions; run §2 verification; read the code end to end |
| Day 1 | Understand every module well enough to rewrite `risk.py` and the A-S formula from memory; run `make bench`; adapt to real API when available |
| Day 2 AM | Tune for the real scoring rule; add one improvement from `features.md` roadmap; update docs |
| Day 2 PM | Fresh-clone `make run`; regenerate numbers; finalise SUBMISSION.md |
| ≥ 2 h before deadline | Freeze: `git rev-parse HEAD`, send name + roll + "Problem 3 – Adversarial Market-Making Agent" + repo URL + SHA. No pushes after. |

## 10. Defence preparation (20 % of grade)
Be able to answer without looking:
1. Derive reservation price and spread; what are the model's assumptions and where do they fail here?
2. Why microprice, not mid? Why markout for toxicity, not volume alone?
3. What happens at the inventory cap during a one-way trend? (Only the reducing side quotes; show the Hypothesis test.)
4. Why did the defended agent lose head-to-head? (Volume given up; scoring-rule dependent.)
5. How do you know you did not overfit? (Disjoint seeds, scenario suite, ablation, CIs.)
6. Live change requests: halve the cap, add fees, add latency, switch to per-side toxicity — know which file and test change.
7. 10× scale bottlenecks and remediation (architecture.md §6).

## 11. Final checklist
- [ ] `make test` and `make run` pass from a fresh clone (Docker)
- [ ] `requirements.txt` fully pinned; Docker base image pinned
- [ ] No hardcoded values tied to sample data; tuning seeds ≠ eval seeds
- [ ] SUBMISSION.md placeholders filled, ≤ 800 words, numbers regenerated by you
- [ ] Commit SHA recorded; no commits after deadline
