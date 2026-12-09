# Training, Out-of-Sample Evaluation & Benchmarking

## 1. Disjoint Seed Separation

Every pipeline stage uses strictly non-overlapping random seeds to prevent evaluation data leakage:

| Purpose | Seed Partition | Learning Enabled | Source |
|---|---|---:|---|
| Heuristic Calibration | `TUNE_SEEDS = (0..5)` | Static grid search | [`benchmarks/tune.py`](../benchmarks/tune.py) |
| LinUCB Policy Training | `TRAIN_SEEDS = (100..107)` | Yes (`3` epochs, `456` updates) | [`benchmarks/train_bandit.py`](../benchmarks/train_bandit.py) |
| Holdout Validation Gate | `VAL_SEEDS = (500..503)` | No (`freeze_learning=True`) | [`benchmarks/train_bandit.py`](../benchmarks/train_bandit.py) |
| Core Tournament Eval | `EVAL_BASE_SEED = 1000` | No (`freeze_learning=True`) | [`amm-eval`](../src/amm/cli.py) |
| Untouched OOS Evaluation | `base_seed = 1500` | No (`freeze_learning=True`) | [`benchmarks/evaluate_oos.py`](../benchmarks/evaluate_oos.py) |
| Controlled 4-Way Comparison | `base_seed = 2000` | No (`freeze_learning=True`) | [`benchmarks/benchmark_4way.py`](../benchmarks/benchmark_4way.py) |

---

## 2. Disjoint LinUCB Strategy Selection ([`src/amm/bandit.py`](../src/amm/bandit.py))

Grid search (`benchmarks/tune.py`) calibrates fixed static hyperparameters (`TUNE_SEEDS 0..5`). Machine learning is applied specifically to **contextual strategy selection**: mapping observable microstructure state to the optimal approved quoting policy.

- **Model:** Disjoint LinUCB (`BanditConfig(alpha=0.65, l2_reg=1.0, seed=42, max_weight_norm=25.0, reward_scale=40.0)`).
- **8-D Bounded Feature Vector:** `[1.0, mean_vpin, max_vpin, min(1, sigma/4), mean_abs_ofi, min(1, markout/6), min(1, max_abs_inv/40), min(1, dd/350)]`, with `math.isfinite()` checks enforced prior to clamping.
- **Risk-Adjusted Reward:**
  `raw = WindowPnL - 0.20 * max(0, delta_DD) - 1.5 * max(0, Markout - 2.0) - 0.03 * q_end^2`, normalized and clipped via `clip(raw / 40.0, -5.0, +5.0)`.
- **Checkpoint Integrity:** Pure JSON persistence ([`checkpoints/contextual_bandit.json`](../checkpoints/contextual_bandit.json), [`checkpoints/training_metrics.json`](../checkpoints/training_metrics.json)), strict shape/finiteness validation on load, and `detect_degenerate_policy()` verification.

### Epoch Convergence (`TRAIN_SEEDS = 100..107`) & Holdout Validation (`VAL_SEEDS = 500..503`)

| Epoch | Mean Train PnL (ticks) | Cumulative Updates | `dTheta` (L2) | Arm Pulls (`adv` / `def_wide` / `pure_as` / `naive`) |
|---:|---:|---:|---:|---:|
| 1 | `+149.0` | `152` | `3.0423` | `19` / `131` / `1` / `1` |
| 2 | `+235.2` | `304` | `0.4276` | `27` / `275` / `1` / `1` |
| 3 | `+404.0` | `456` | `0.6515` | `51` / `403` / `1` / `1` |

| Holdout Agent (`VAL_SEEDS`, `0` Violations) | Mean PnL (ticks) | Step Sharpe | Mean Max DD |
|---|---:|---:|---:|
| `agentic_bandit_mm` *(frozen checkpoint)* | **`+100.6`** | **`1.10`** | **`87.3`** |
| `adversarial_mm` *(static baseline)* | `+86.6` | `0.45` | `168.0` |
| `hybrid_rule_mm` *(rule selector)* | `+26.6` | `0.01` | `144.2` |

---

## 3. Untouched Out-of-Sample Evaluation (`base_seed = 1500`)

Evaluated across 6 suites (4 episodes/suite, 24 total episodes, `0` invariant violations):

| Suite | `agentic_bandit_mm` Mean PnL / Sharpe / DD | `adversarial_mm` Mean PnL / Sharpe / DD | `hybrid_rule_mm` Mean PnL |
|---|---|---|---|
| `benign` | **`+1767.4` / `11.86` / `81.5`** | `+64.7` / `0.76` / `172.6` | `+797.9` |
| `toxic_informed` | `+105.2` / **`1.34` / `89.3`** | **`+152.0`** / `0.94` / `131.8` | `+30.2` |
| `flash_crash` | `+71.3` / `1.39` / `133.0` | **`+285.4` / `2.05` / `100.2`** | `+10.2` |
| `spoofing` | **`+395.4` / `3.17` / `105.9`** | `-19.4` / `-0.27` / `215.0` | `+105.5` |
| `dynamic_4phase_switch` | **`+943.2` / `6.99` / `89.8`** | `+57.5` / `0.53` / `155.4` | `+440.9` |
| `oos_randomized_stress` | `+274.3` / `1.09` / **`87.2`** | **`+388.6` / `1.18`** / `182.2` | `+147.0` |

*Key observation:* Under static `flash_crash` and continuous `oos_randomized_stress`, original `adversarial_mm` captured higher bounce PnL (`+285.4` vs `+71.3` and `+388.6` vs `+274.3`) because the bandit favors wider defensive quoting to cap drawdown (`87.2` vs `182.2` ticks). Under non-stationary `dynamic_4phase_switch`, `agentic_bandit_mm` led substantially (`+943.2` vs `+57.5`).

---

## 4. Controlled 4-Way Shared-LOB Benchmark (`base_seed = 2000`)

All strategies compete simultaneously on the same Limit Order Book across 6 suites (`8` episodes/suite, `48` total episodes, **`0` invariant violations**):

| Suite | Agent | Mean PnL (±95% CI) | Total PnL | Step Sharpe | Mean Max DD | Fill Rate | Maker % | Switches | p99 (us) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `benign` | `agentic_mm` | **`+1464.6 (±1054.9)`** | **`+11716.7`** | **`9.48`** | **`104.7`** | `19.81%` | `100.0%` | `1.0` | `343.5` |
| `benign` | `hybrid_rule_mm` | `+457.6 (±415.3)` | `+3661.1` | `3.22` | `147.0` | `11.29%` | `97.7%` | `2.1` | `129.8` |
| `benign` | `adversarial_mm` | `+80.3 (±185.5)` | `+642.1` | `0.56` | `171.8` | `8.20%` | `94.9%` | `0.0` | `54.7` |
| `toxic_informed` | `agentic_mm` | **`+349.6 (±237.9)`** | **`+2797.1`** | **`3.12`** | **`73.1`** | `8.88%` | `100.0%` | `1.2` | `321.4` |
| `toxic_informed` | `adversarial_mm` | `+122.7 (±232.3)` | `+981.7` | `0.42` | `133.5` | `7.71%` | `97.6%` | `0.0` | `65.7` |
| `flash_crash` | `agentic_mm` | `+39.2 (±99.7)` | `+313.4` | `0.45` | **`65.5`** | `2.77%` | `100.0%` | `1.1` | `327.0` |
| `flash_crash` | `adversarial_mm` | **`+92.1 (±126.0)`** | **`+737.1`** | **`0.77`** | `83.2` | `3.34%` | `99.3%` | `0.0` | `67.1` |
| `spoofing` | `agentic_mm` | **`+451.9 (±187.4)`** | **`+3615.3`** | **`3.14`** | **`80.9`** | `17.97%` | `100.0%` | `1.0` | `341.8` |
| `spoofing` | `adversarial_mm` | `+59.4 (±107.4)` | `+475.2` | `0.40` | `153.4` | `13.91%` | `92.0%` | `0.0` | `70.9` |
| `dynamic_4phase` | `agentic_mm` | **`+692.8 (±337.0)`** | **`+5542.5`** | **`5.08`** | **`100.1`** | `12.83%` | `100.0%` | `1.9` | `337.7` |
| `dynamic_4phase` | `hybrid_rule_mm` | `+101.0 (±182.6)` | `+808.2` | `0.81` | `191.2` | `10.19%` | `98.0%` | `2.5` | `136.3` |
| `dynamic_4phase` | `adversarial_mm` | `-3.6 (±138.2)` | `-28.9` | `-0.03` | `180.8` | `7.83%` | `97.7%` | `0.0` | `76.4` |
| `oos_stress_2025` | `agentic_mm` | `+18.7 (±48.0)` | `+149.3` | **`0.22`** | `74.9` | `2.33%` | `100.0%` | `2.4` | `729.0` |
| `oos_stress_2025` | `hybrid_rule_mm` | **`+24.9 (±70.0)`** | **`+199.4`** | `0.06` | **`69.0`** | `2.89%` | `95.3%` | `4.0` | `344.0` |
| `oos_stress_2025` | `adversarial_mm` | `-19.9 (±65.2)` | `-159.0` | `-0.43` | `103.3` | `3.62%` | `97.7%` | `0.0` | `206.4` |

*(Unprotected `pure_as_mm` (`-312.0` to `-367.7`) and `naive_mm` (`-648.4` to `+248.9`, MaxDD `489.2–1273.7`) trailed significantly due to informed pick-off losses.)*

---

## 5. CPU & Memory Profile (`reports/performance_profile.json`)

Profiled across `1,200` regime-switching steps with 4 strategies under `cProfile` + `tracemalloc`:
- **Batch Throughput:** `1,869.8–4,755.2` steps/s unprofiled (`83.9` steps/s under full `cProfile` + `tracemalloc`).
- **Peak Memory Allocation:** **`0.451 MB`** (`240.61 KB` retained at episode end), confirming bounded caches and zero memory leaks.
- **Top `cProfile` `tottime` Hotspots:** `simulator.run_regime_switching_episode` (`2.573s`), `lob.submit_order` (`1.443s`, `15,587` calls), built-in `max` (`1.238s`, `100,310` calls), `hybrid._compute_fast_quote` (`0.814s`), `risk.sanitize` (`0.659s`), `strategy.on_step` (`0.542s`).
- **Latency Isolation:** Synchronous `review_interval=100` places LinUCB `np.linalg.solve` cycles onto 1% boundary ticks (`p99 = 321–729 us`); enabling `async_supervision=True` moves supervisory reasoning off the quote hot path.
