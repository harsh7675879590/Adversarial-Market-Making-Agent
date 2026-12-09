# Controlled Benchmark & Performance Report

## 1. Controlled 4-Way Experiment Setup ([benchmarks/benchmark_4way.py](benchmarks/benchmark_4way.py))
* **Identical Shared-LOB Tournament:** All agents compete simultaneously under identical random seeds (`base_seed = 2000`, `8` episodes/suite across 6 suites = `48` total episodes, disjoint from `TUNE_SEEDS`, `TRAIN_SEEDS`, and `VAL_SEEDS`).
* **Competitors:** `naive_mm` (`NaiveSymmetricMarketMaker`), `pure_as_mm` (`AvellanedaStoikovBaseline`), `adversarial_mm` (original), `hybrid_rule_mm` (rule-based hybrid), and `agentic_mm` (frozen 456-step LinUCB checkpoint).

---

## 2. Multi-Seed Comparison Table ([reports/benchmark_4way.json](reports/benchmark_4way.json))

**Audit Result:** **`0` invariant violations** across all `48` episodes.

| Suite | Agent | Mean PnL (±95% CI) | Total PnL | Step Sharpe | Mean Max DD | Fill Rate | Maker % | Switches | p99 (us) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `benign` | `agentic_mm` | **`+1464.6 (±1054.9)`** | **`+11716.7`** | **`9.48`** | **`104.7`** | `19.81%` | `100.0%` | `1.0` | `795.1` |
| `benign` | `hybrid_rule_mm` | `+457.6 (±415.3)` | `+3661.1` | `3.22` | `147.0` | `11.29%` | `97.7%` | `2.1` | `375.3` |
| `benign` | `adversarial_mm` | `+80.3 (±185.5)` | `+642.1` | `0.56` | `171.8` | `8.20%` | `94.9%` | `0.0` | `192.1` |
| `benign` | `pure_as_mm` | `-312.0 (±64.1)` | `-2496.0` | `-2.88` | `368.9` | `10.45%` | `95.2%` | `0.0` | `65.5` |
| `benign` | `naive_mm` | `+248.9 (±199.7)` | `+1991.6` | `0.70` | `489.2` | `5.69%` | `96.1%` | `0.0` | `52.1` |
| `toxic_informed` | `agentic_mm` | **`+349.6 (±237.9)`** | **`+2797.1`** | **`3.12`** | **`73.1`** | `8.88%` | `100.0%` | `1.2` | `765.3` |
| `toxic_informed` | `adversarial_mm` | `+122.7 (±232.3)` | `+981.7` | `0.42` | `133.5` | `7.71%` | `97.6%` | `0.0` | `257.6` |
| `toxic_informed` | `pure_as_mm` / `naive` | `-345.7` / `-325.5` | `-2765.6` / `-2604.1` | `-3.92` / `-0.93` | `356.1` / `683.6` | `20.0%` / `14.8%` | `82.0%` / `93.2%` | `0.0` | `85.4` / `52.6` |
| `flash_crash` | `agentic_mm` | `+39.2 (±99.7)` | `+313.4` | `0.45` | **`65.5`** | `2.77%` | `100.0%` | `1.1` | `765.9` |
| `flash_crash` | `adversarial_mm` | **`+92.1 (±126.0)`** | **`+737.1`** | **`0.77`** | `83.2` | `3.34%` | `99.3%` | `0.0` | `273.8` |
| `flash_crash` | `pure_as_mm` / `naive` | `-362.1` / `-64.6` | `-2896.6` / `-517.0` | `-3.76` / `-0.41` | `368.0` / `745.3` | `26.5%` / `28.8%` | `87.7%` / `84.9%` | `0.0` | `82.8` / `52.8` |
| `spoofing` | `agentic_mm` | **`+451.9 (±187.4)`** | **`+3615.3`** | **`3.14`** | **`80.9`** | `17.97%` | `100.0%` | `1.0` | `761.3` |
| `spoofing` | `adversarial_mm` | `+59.4 (±107.4)` | `+475.2` | `0.40` | `153.4` | `13.91%` | `92.0%` | `0.0` | `272.1` |
| `dynamic_4phase` | `agentic_mm` | **`+692.8 (±337.0)`** | **`+5542.5`** | **`5.08`** | **`100.1`** | `12.83%` | `100.0%` | `1.9` | `724.3` |
| `dynamic_4phase` | `hybrid_rule_mm` | `+101.0 (±182.6)` | `+808.2` | `0.81` | `191.2` | `10.19%` | `98.0%` | `2.5` | `351.2` |
| `dynamic_4phase` | `adversarial_mm` | `-3.6 (±138.2)` | `-28.9` | `-0.03` | `180.8` | `7.83%` | `97.7%` | `0.0` | `215.8` |
| `oos_stress_2025` | `agentic_mm` | `+18.7 (±48.0)` | `+149.3` | **`0.22`** | `74.9` | `2.33%` | `100.0%` | `2.4` | `750.5` |
| `oos_stress_2025` | `hybrid_rule_mm` | **`+24.9 (±70.0)`** | **`+199.4`** | `0.06` | **`69.0`** | `2.89%` | `95.3%` | `4.0` | `360.8` |
| `oos_stress_2025` | `adversarial_mm` | `-19.9 (±65.2)` | `-159.0` | `-0.43` | `103.3` | `3.62%` | `97.7%` | `0.0` | `225.0` |

*Note on shared-LOB interaction:* Under competitive shared-book quoting, `agentic_mm` earned `100.0%` maker fills across all suites (`-5,023.7` ticks maker rebate earned in `benign`) and cut drawdown by `21–48%` vs static `adversarial_mm`. On `flash_crash`, static `adversarial_mm` still led on PnL (`+92.1` vs `+39.2`).

---

## 3. CPU & Memory Performance Profile ([reports/performance_profile.json](reports/performance_profile.json))
Profiled `1,200` steps across all 4 strategies under `cProfile` + `tracemalloc`:
* **Throughput:** `1,445–1,668` simulator steps/sec across `8`-episode batches (`87.7` steps/sec under heavy `cProfile` + `tracemalloc` instrumentation).
* **Peak Memory Footprint:** **`0.451 MB`** (`240.66 KB` current at end of episode), confirming zero memory leaks.
* **Latency Distribution Analysis:** `agentic_mm` median (`p50`) stays around `~68–71 us`, while synchronous `review_interval=100` places the periodic LinUCB (`np.linalg.solve`) orchestration cycle onto exact `1%` boundary ticks—lifting **`p99` to `724–795 us`** (`< 1 ms`), vs `192–274 us` for static `adversarial_mm`. Using `async_supervision=True` removes even this periodic `p99` bump from `on_step()`.
* **Top `cProfile` Hotspots (`tottime`):** `lob.submit_order` (`1.389s`, `15,587` calls), built-in `max` (`1.247s`, `100,310` calls), `hybrid._compute_fast_quote` (`0.789s`), `risk.sanitize` (`0.644s`, `6,000` calls), `strategy.on_step` (`0.492s`).
