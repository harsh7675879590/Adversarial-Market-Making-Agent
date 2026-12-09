# Out-of-Sample Evaluation Report

## 1. Evaluation Protocol ([benchmarks/evaluate_oos.py](benchmarks/evaluate_oos.py))
Evaluated on untouched `EVAL_BASE_SEED + 500` (`base_seed = 1500`, `4` episodes per suite, `freeze_learning = True`) using the saved 456-step LinUCB checkpoint ([contextual_bandit.json](checkpoints/contextual_bandit.json)) competing head-to-head on a shared LOB against `hybrid_rule_mm`, original `adversarial_mm`, `pure_as_mm`, and `naive_mm`.

---

## 2. Suite-by-Suite Results ([reports/oos_evaluation.json](reports/oos_evaluation.json))

**Invariant Audit:** **`0` invariant violations** across all 6 evaluation suites (24 total episodes, 100% deterministic replay verified in `tests/test_validation_oos.py`).

| Suite | Agent | Mean PnL (ticks) | Step Sharpe | Mean Max DD | 5-Step Markout | Max \|Q\| |
|---|---|---:|---:|---:|---:|---:|
| `benign` | `agentic_bandit_mm` | **`+1767.4`** | **`11.86`** | **`81.5`** | **`+0.97`** | 12 |
| `benign` | `hybrid_rule_mm` | `+797.9` | `5.81` | `129.4` | `+0.55` | 14 |
| `benign` | `adversarial_mm` | `+64.7` | `0.76` | `172.6` | `-0.17` | 11 |
| `toxic_informed` | `agentic_bandit_mm` | `+105.2` | **`1.34`** | **`89.3`** | **`-0.18`** | 8 |
| `toxic_informed` | `adversarial_mm` | **`+152.0`** | `0.94` | `131.8` | `-0.25` | 9 |
| `flash_crash` | `agentic_bandit_mm` | `+71.3` | `1.39` | `133.0` | `-0.78` | 8 |
| `flash_crash` | `adversarial_mm` | **`+285.4`** | **`2.05`** | **`100.2`** | **`+0.62`** | 6 |
| `spoofing` | `agentic_bandit_mm` | **`+395.4`** | **`3.17`** | **`105.9`** | **`+0.07`** | 9 |
| `spoofing` | `adversarial_mm` | `-19.4` | `-0.27` | `215.0` | `-0.31` | 8 |
| `dynamic_4phase_switch` | `agentic_bandit_mm` | **`+943.2`** | **`6.99`** | **`89.8`** | **`+0.91`** | 11 |
| `dynamic_4phase_switch` | `hybrid_rule_mm` | `+440.9` | `2.82` | `206.7` | `+0.29` | 40 |
| `dynamic_4phase_switch` | `adversarial_mm` | `+57.5` | `0.53` | `155.4` | `+0.09` | 9 |
| `oos_randomized_stress` | `agentic_bandit_mm` | `+274.3` | `1.09` | **`87.2`** | `-0.43` | 7 |
| `oos_randomized_stress` | `adversarial_mm` | **`+388.6`** | **`1.18`** | `182.2` | `-0.35` | 7 |

*(Baselines `pure_as_mm` (`-268.5` to `-365.8`) and `naive_mm` (`-592.3` to `+126.5`, DD `489.7–1503.6`) consistently trailed toxicity-aware agents.)*

---

## 3. Quantitative Interpretation
* `agentic_bandit_mm` was the **most consistent risk-adjusted performer**: positive Mean PnL in **6/6** suites, lowest drawdown in **5/6** suites (`81.5–133.0` ticks), and **`Max|Q| <= 12`** across all runs.
* On static `flash_crash` and continuous `oos_randomized_stress`, original `adversarial_mm` captured higher raw bounce PnL (`+285.4` vs `+71.3` and `+388.6` vs `+274.3`) because the bandit's learned preference for `defensive_wide_mm` widened spreads and reduced fill volume to cap drawdown (`87.2` vs `182.2` on OOS stress).
* Under `dynamic_4phase_switch` (the non-stationary scenario for which multi-agent supervision was built), `agentic_bandit_mm` achieved **`+943.2` PnL (`6.99` Step Sharpe)** vs static `adversarial_mm` `+57.5` (`0.53` Step Sharpe).
