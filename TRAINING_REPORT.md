# Training Report — LinUCB Contextual Bandit Strategy Selector

## 1. Why Contextual Bandit Learning (vs Rule Tuning)
Grid search (`benchmarks/tune.py`) calibrates fixed static hyperparameters (`TUNE_SEEDS 0..5`) and is **not** machine learning. The trainable ML problem identified in this architecture is **context-dependent strategy selection**: mapping real-time observable microstructure features `(vpin, max_vpin, sigma, ofi, adverse_markout, inventory, drawdown)` to the approved strategy arm (`adversarial_mm`, `defensive_wide_mm`, `pure_as_mm`, `naive_mm`) that maximizes risk-adjusted window reward.

---

## 2. Algorithm, Features & Reward Specification ([src/amm/bandit.py](src/amm/bandit.py))
* **Model:** Disjoint LinUCB (`BanditConfig(alpha=0.65, l2_reg=1.0, seed=42, max_weight_norm=25.0, reward_scale=40.0)`).
* **8-D Bounded Feature Vector (`x`):** `[1.0, mean_vpin, max_vpin, min(1, sigma/4), mean_abs_ofi, min(1, markout/6), min(1, max_abs_inv/40), min(1, dd/350)]`. Non-finite inputs are rejected before clamping.
* **Risk-Adjusted Reward:**
  $$\text{raw} = \text{WindowPnL} - 0.20 \max(0, \Delta\text{DD}) - 1.5 \max(0, \text{Markout} - 2.0) - 0.03 \cdot q_{\text{end}}^2$$
  Normalized and bounded via $\text{clip}(\text{raw} / 40.0, -5.0, +5.0)$.
* **Exploration vs Evaluation Separation:** During training (`freeze_learning=False`), LinUCB adds UCB bonus $\alpha \sqrt{x^\top A_a^{-1} x}$. During validation and evaluation (`freeze_learning=True`), $\alpha = 0$ and updates are disabled.

---

## 3. Strict Dataset / Seed Separation ([benchmarks/train_bandit.py](benchmarks/train_bandit.py))
| Purpose | Seeds | Mutable Learning? |
|---|---|---|
| Static Heuristic Calibration (`benchmarks/tune.py`) | `TUNE_SEEDS = (0..5)` | Static grid search |
| LinUCB Contextual Training | `TRAIN_SEEDS = (100..107)` (mixed preset switch + OOS stress schedules) | Yes (`3` epochs, `456` updates) |
| Holdout Validation & Model Selection Gate | `VAL_SEEDS = (500..503)` | No (`freeze_learning=True`) |
| Untouched Final Evaluation (`evaluate_oos.py` / `benchmark_4way.py`) | `EVAL_BASE_SEED = 1000+` (`1500+`, `2000+`) | No (`freeze_learning=True`) |

---

## 4. Training Convergence & Holdout Validation Results
Saved artifacts: [contextual_bandit.json](checkpoints/contextual_bandit.json) and [training_metrics.json](checkpoints/training_metrics.json).

### Epoch-by-Epoch Convergence (`TRAIN_SEEDS`)
| Epoch | Mean Train PnL (ticks) | Cumulative Updates | $\Delta\theta$ (`L2`) | Arm Pulls (`adv` / `def_wide` / `pure_as` / `naive`) | Degenerate? |
|---:|---:|---:|---:|---|:---:|
| 1 | `+149.0` | `152` | `3.0423` | `19` / `131` / `1` / `1` | No |
| 2 | `+235.2` | `304` | `0.4276` | `27` / `275` / `1` / `1` | No |
| 3 | `+404.0` | `456` | `0.6515` | `51` / `403` / `1` / `1` | No |

*Mean Reward by Arm after Epoch 3:* `defensive_wide_mm` **`+0.2856`**, `adversarial_mm` `-0.2484`, `naive_mm` `-2.1904`, `pure_as_mm` `-4.7296` (non-toxicity baselines incurred heavy adverse-selection/drawdown penalties under exploration, steering the policy cleanly toward `defensive_wide_mm` & `adversarial_mm`).

### Frozen Holdout Validation (`VAL_SEEDS = [500, 501, 502, 503]`, `0` Violations)
| Agent | Mean PnL (ticks) | Step Sharpe | Mean Max DD (ticks) |
|---|---:|---:|---:|
| `agentic_bandit_mm` *(frozen checkpoint)* | **`+100.6`** | **`1.10`** | **`87.3`** |
| `adversarial_mm` *(static baseline)* | `+86.6` | `0.45` | `168.0` |
| `hybrid_rule_mm` *(rule selector)* | `+26.6` | `0.01` | `144.2` |

**Safety & Checkpointing Guarantees:** Safe JSON serialization (no `pickle`), automatic `.prev.json` backup + `rollback_checkpoint`, strict shape/finiteness validation on load, and `detect_degenerate_policy()` checks pass (`validation_passed: true`).
