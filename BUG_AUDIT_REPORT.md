# Bug Audit Report

## 1. Scope & Methodology
Read-only codebase audit and adversarial edge-case review covering `src/amm/` (`types.py`, `lob.py`, `toxicity.py`, `strategy.py`, `risk.py`, `adversaries.py`, `simulator.py`, `adapter.py`, `cli.py`, `hybrid.py`, `orchestrator.py`, `bandit.py`, `llm_reasoner.py`), `benchmarks/`, and `tests/`. Every confirmed bug was fixed without altering core financial semantics and verified with automated regression tests.

---

## 2. Confirmed Bugs & Resolutions

### Critical / High-Priority Fixes (Earlier & Current Audit Cycles)

1. **Duplicate Partial-Fill Collision in `AgentRunner._seen_fill_keys`** ([adapter.py](src/amm/adapter.py))
   - **Root Cause:** Fill deduplication keyed only on `(f.timestamp, f.order_id, f.qty)` and flushed the entire cache set when exceeding `20,000` entries, dropping valid same-timestamp equal-size partial fills and risking duplicate replay after flush.
   - **Fix:** Switched to an LRU `OrderedDict` (`move_to_end`) keyed on `(timestamp, order_id, side, price_ticks, qty, is_maker, fee_ticks, intra_batch_occ)`.
   - **Regression Test:** `test_partial_fill_same_ts_same_order_and_send_error_persistence_and_threading` ([test_audit_regressions.py](tests/test_audit_regressions.py)).

2. **Lost `send_quotes()` Error State Across Valid Poll Ticks** ([adapter.py](src/amm/adapter.py))
   - **Root Cause:** `AgentRunner.step()` reset `self.bad_ticks = 0` after `parse_observation` succeeded, hiding repeated `send_quotes()` exceptions (`0 -> 1 -> 0`).
   - **Fix:** Reset `bad_ticks` and `send_errors` only after `send_quotes()` succeeds; return fail-closed `reason="adapter_send_error"` on failure.
   - **Regression Test:** `test_partial_fill_same_ts_same_order_and_send_error_persistence_and_threading`.

3. **Uncontrolled Resting Exposure on `cancel_existing=False` & Kill-Switch Unwind** ([risk.py](src/amm/risk.py), [simulator.py](src/amm/simulator.py))
   - **Root Cause:** `RiskGuard.sanitize` preserved `cancel_existing=intent.cancel_existing` during kill-switch inventory unwinds and did not subtract open resting order quantities from headroom when `cancel_existing=False`.
   - **Fix:** Forced `cancel_existing=True` whenever `kill_switch_tripped` is active or open resting orders exceed headroom; wired open resting bid/ask exposure checks into both `RiskGuard` and `run_regime_switching_episode`.
   - **Regression Test:** `test_risk_guard_cancel_existing_override_and_resting_headroom`.

4. **Tightened Supervisory Risk Caps Not Enforced on Next Tick** ([hybrid.py](src/amm/hybrid.py))
   - **Root Cause:** When `RiskSupervisorAgent` tightened `max_drawdown_cap` or `max_inventory_cap` without setting `force_halt=True`, `_active_policy.config` updated, but `HybridAgenticMarketMaker.on_step()` lacked an internal `RiskGuard` synchronized to the tighter caps while outer `simulator.py` held static `AgentConfig` limits.
   - **Fix:** Added a synchronized `_local_guard = RiskGuard(...)` enforced at the end of `HybridAgenticMarketMaker.on_step()`.
   - **Regression Test:** `test_stage2_tightened_risk_enforcement_and_no_secret_in_traceback` ([test_hybrid_agents.py](tests/test_hybrid_agents.py)).

5. **Gemini API Key Exposure Risk in Chained `HTTPError.url` Tracebacks** ([llm_reasoner.py](src/amm/llm_reasoner.py))
   - **Root Cause:** Gemini `?key=` auth embedded the token in `req.full_url`; chaining `raise RuntimeError(...) from exc` kept `HTTPError.url` attached on tracebacks.
   - **Fix:** Suppressed exception chaining (`from None`) in `_post_completion`.
   - **Regression Test:** `test_stage2_tightened_risk_enforcement_and_no_secret_in_traceback`.

6. **`BatchedLLMSupervisor` Empty Context & Missing `fallback_used` on Shadow Reject** ([llm_reasoner.py](src/amm/llm_reasoner.py), [orchestrator.py](src/amm/orchestrator.py))
   - **Root Cause:** First batched call passed `{}` from `MarketAnalystAgent`, omitting live risk/strategy state; additionally, `AgentOrchestrator.run_cycle` hardcoded `fallback_used=False` in `PolicyTapeEntry` when the shadow validation gate rejected a candidate.
   - **Fix:** Propagated full active state context into `MarketAnalystAgent.analyze(telemetry, context=...)` and fixed `PolicyTapeEntry.fallback_used = not accepted`.
   - **Regression Tests:** `test_batched_llm_supervisor_makes_one_http_call_per_window` and `test_hybrid_shadow_gate_and_auto_rollback_and_hysteresis` ([test_hybrid_agents.py](tests/test_hybrid_agents.py)).

7. **`NaN` Bypass in Config Bounds & Python `min(1.0, NaN)` Bandit Clamp** ([types.py](src/amm/types.py), [bandit.py](src/amm/bandit.py))
   - **Root Cause:** Range comparisons (`tick_size <= 0`, `min(1.0, float("nan")) == 1.0`) silently passed `float("nan")` instead of rejecting.
   - **Fix:** Added explicit `math.isfinite()` checks across `MarketConfig`, `AgentConfig`, and `extract_context_features` before clamping.
   - **Regression Tests:** `test_simulator_final_step_dd_validation_configs_baselines_and_stp_off` and `test_bandit_config_bounds_and_nonfinite_rejection`.

---

### Medium / Low-Priority Fixes

8. **Final-Step Equity Missing from `max_drawdown_ticks`** ([simulator.py](src/amm/simulator.py)) — Updated `peak_equity` and `max_drawdown` on `final_pnl` after final step trades settle (also fixed final step `step_pnls` telescoping so `sum(step_pnls) == final_pnl`).
9. **Replay Diagnostics Mismatch & Strategy-Switch Rollback Baseline** ([hybrid.py](src/amm/hybrid.py)) — Updated `_apply_replay_entry` to restore diagnostic counters (`strategy_switches`, `rollback_count`, `veto_count`, `fallback_count`, `regime_counts`), recorded async supervisory latencies, and tracked `_promotion_dd_baseline` on strategy-only switches.
10. **Strict Feed Boolean / ID Coercion & L1/L2 Consistency** ([adapter.py](src/amm/adapter.py)) — Rejected string `"false"` for `is_maker`, `bool` order/trade IDs, and contradictory L1 vs L2 top-of-book payloads.
11. **`_atomic_write_text` FD Leak Guard & Sample Trace Equity Sync** ([cli.py](src/amm/cli.py)) — Closed raw file descriptors cleanly if `os.fdopen` fails; computed chart trace `equity` at post-step ledger state; corrected Sharpe KPI label to `sqrt(N)`.

---

## 3. Known Architectural Limitations
- **`lob._remove_resting_order` uses `list.remove`** (`O(levels)` price-ladder removal; minimal impact at ~6–20 active depth levels).
- **Market-Wide `c2t` Ratio:** Includes normal `anchor_lp` and market-maker quote refreshes alongside adversarial spoofer cancels.
- **Simulation Only:** `TournamentAdapter` defines the wire boundary cleanly, but concrete live exchange WebSocket/REST execution and durable database persistence remain out of scope for offline simulator execution.
