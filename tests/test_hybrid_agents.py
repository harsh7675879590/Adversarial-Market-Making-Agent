"""Unit, chaos, deterministic replay, async worker, and regime-switching tests for HybridAgenticMarketMaker."""

from __future__ import annotations

import math
from typing import Any

from amm.adversaries import PRESET_REGIMES
from amm.hybrid import (
    AdaptiveParameterAgent,
    HybridAgenticMarketMaker,
    MarketAnalystAgent,
    PerformanceEvaluationAgent,
    PolicyEnvelope,
    RiskSupervisorAgent,
    StrategySelectionAgent,
    WindowTelemetry,
    default_regime_switch_schedule,
    run_hybrid_regime_switch_benchmark,
)
from amm.simulator import run_regime_switching_episode, run_tournament_episode
from amm.strategy import AdversarialMarketMaker, NaiveSymmetricMarketMaker
from amm.types import AgentConfig


class _ChaosReasoner:
    """Simulates a misbehaving / hallucinating / malicious LLM backend."""

    def __init__(self, mode: str) -> None:
        self.mode = mode

    def infer(self, role: str, telemetry: WindowTelemetry, context: dict[str, Any]) -> dict[str, Any]:
        if self.mode == "raise":
            raise TimeoutError("LLM gateway timeout")
        if self.mode == "nan_and_bounds":
            if role == "market_analyst":
                return {"regime": "benign", "confidence": 0.9, "toxicity_score": 0.2}
            if role == "strategy_selector":
                return {"strategy_name": "adversarial_mm"}
            if role == "adaptive_parameter":
                return {
                    "gamma_base": 99.0,  # out of bounds -> must clamp
                    "toxicity_spread_coeff": 100.0,
                    "vpin_defensive_threshold": 0.10,
                    "vpin_halt_threshold": 0.99,
                    "base_order_qty": 999,
                }
            if role == "risk_supervisor":
                return {"approved": True, "force_halt": False, "max_inventory_cap": 1000, "max_drawdown_cap": 9999.0}
        if self.mode == "garbage":
            return {"unexpected": "schema"}  # missing required fields -> fail closed
        return {}


def test_hybrid_regime_switching_deterministic_and_tape_replay() -> None:
    schedule = default_regime_switch_schedule(steps_per_phase=150)

    mm1 = HybridAgenticMarketMaker(review_interval=50)
    r1 = run_regime_switching_episode([mm1, NaiveSymmetricMarketMaker()], schedule=schedule, seed=3100)
    diag1 = mm1.supervisory_diagnostics()

    assert r1["hybrid_agentic_mm"]["invariant_violations"] == 0
    assert r1["hybrid_agentic_mm"]["step_count"] == 600
    assert abs(r1["hybrid_agentic_mm"]["step_pnls_sum"] - r1["hybrid_agentic_mm"]["pnl_ticks"]) < 1e-6
    assert diag1["policy_tape_len"] == 12  # 600 / 50 windows

    # Replaying recorded PolicyTape must reproduce bit-for-bit identical PnL & volume.
    tape = diag1["policy_tape"]
    mm_replay = HybridAgenticMarketMaker(review_interval=50, replay_tape=tape)
    r_rep = run_regime_switching_episode([mm_replay, NaiveSymmetricMarketMaker()], schedule=schedule, seed=3100)
    assert r_rep["hybrid_agentic_mm"]["pnl_ticks"] == r1["hybrid_agentic_mm"]["pnl_ticks"]
    assert r_rep["hybrid_agentic_mm"]["volume"] == r1["hybrid_agentic_mm"]["volume"]
    diag_rep = mm_replay.supervisory_diagnostics()
    assert diag_rep["strategy_switches"] == diag1["strategy_switches"]
    assert diag_rep["rollback_count"] == diag1["rollback_count"]
    assert diag_rep["veto_count"] == diag1["veto_count"]
    assert diag_rep["fallback_count"] == diag1["fallback_count"]
    assert diag_rep["regime_counts"] == diag1["regime_counts"]


def test_hybrid_llm_chaos_clamping_tighten_only_and_fallback() -> None:
    base = AgentConfig(agent_id="hybrid_agentic_mm", max_inventory=40, max_drawdown_ticks=350.0)
    env = PolicyEnvelope()

    # 1) Out-of-bounds parameter recommendation + attempted risk relaxation must be clamped / vetoed.
    chaos_bounds = _ChaosReasoner("nan_and_bounds")
    mm_clamped = HybridAgenticMarketMaker(
        base_config=base,
        envelope=env,
        review_interval=25,
        analyst=MarketAnalystAgent(chaos_bounds),
        selector=StrategySelectionAgent(chaos_bounds),
        param_agent=AdaptiveParameterAgent(chaos_bounds),
        risk_supervisor=RiskSupervisorAgent(chaos_bounds),
    )
    res_clamped = run_tournament_episode([mm_clamped], regime=PRESET_REGIMES["benign"], seed=3200)
    assert res_clamped["hybrid_agentic_mm"]["invariant_violations"] == 0
    diag = mm_clamped.supervisory_diagnostics()
    assert env.gamma_range[0] <= diag["active_gamma_base"] <= env.gamma_range[1]
    assert env.tox_coeff_range[0] <= diag["active_toxicity_coeff"] <= env.tox_coeff_range[1]
    assert env.vpin_def_range[0] <= diag["active_vpin_def"] <= env.vpin_def_range[1]
    assert all(
        e.max_inventory <= base.max_inventory and e.max_drawdown_ticks <= base.max_drawdown_ticks
        for e in diag["policy_tape"]
    )

    # 2) Timeout / malformed schema cleanly triggers fallback without interrupting quoting or violating invariants.
    for mode in ("raise", "garbage"):
        bad = _ChaosReasoner(mode)
        mm_fb = HybridAgenticMarketMaker(
            base_config=base,
            review_interval=30,
            analyst=MarketAnalystAgent(bad),
        )
        res_fb = run_tournament_episode(
            [mm_fb],
            regime=PRESET_REGIMES["toxic_informed"].__class__(name="short_tox", steps=90),
            seed=3201,
        )
        assert res_fb["hybrid_agentic_mm"]["invariant_violations"] == 0
        assert mm_fb.supervisory_diagnostics()["fallback_count"] == 3


def test_hybrid_shadow_gate_and_auto_rollback_and_hysteresis() -> None:
    env = PolicyEnvelope(strategy_cooldown_windows=2, min_switch_confidence=0.70, rollback_drawdown_delta_ticks=50.0)
    selector = StrategySelectionAgent()
    tel = WindowTelemetry(1, 1, 50, 50, 0.2, 0.25, 0.6, 0.1, 0.0, 1.0, 2.0, 0, 2, 10.0, 0.0, 5, "adversarial_mm")

    # Cooldown not met (windows_since_switch=1 < 2) -> hysteresis must hold current strategy.
    from amm.hybrid import RegimeAssessment
    hold = selector.select(tel, RegimeAssessment("flash_crash", 0.95, 0.9, "stress"), "adversarial_mm", 1, env)
    assert hold.strategy_name == "adversarial_mm" and hold.rationale == "hysteresis_hold"

    # Low confidence -> hysteresis holds even after cooldown elapsed.
    low_conf = selector.select(tel, RegimeAssessment("flash_crash", 0.50, 0.9, "uncertain"), "adversarial_mm", 3, env)
    assert low_conf.strategy_name == "adversarial_mm"

    # PerformanceEvaluationAgent triggers auto-rollback when drawdown delta breaches budget.
    perf = PerformanceEvaluationAgent()
    ev = perf.evaluate(
        telemetry=WindowTelemetry(2, 51, 100, 50, 0.6, 0.7, 1.5, 0.3, 0.2, 2.0, 2.0, 3, 5, -60.0, 80.0, 10, "defensive_wide_mm"),
        pnl_history=[10.0, -60.0],
        promotion_drawdown_baseline=10.0,
        is_adapted=True,
        envelope=env,
    )
    assert ev.rollback_triggered is True

    # Shadow gate rejecting candidate falls back safely to baseline config.
    mm_shadow = HybridAgenticMarketMaker(
        review_interval=25,
        shadow_validate=True,
        shadow_validator=lambda _cfg: False,
    )
    res_s = run_tournament_episode(
        [mm_shadow],
        regime=PRESET_REGIMES["benign"].__class__(name="short_shadow", steps=60),
        seed=3202,
    )
    assert res_s["hybrid_agentic_mm"]["invariant_violations"] == 0
    assert mm_shadow.supervisory_diagnostics()["fallback_count"] >= 1


def test_hybrid_async_worker_nonblocking_and_benchmark_runner() -> None:
    mm_async = HybridAgenticMarketMaker(review_interval=25, async_supervision=True)
    try:
        res = run_tournament_episode(
            [mm_async, AdversarialMarketMaker()],
            regime=PRESET_REGIMES["benign"].__class__(name="async_test", steps=120),
            seed=3300,
        )
        assert res["hybrid_agentic_mm"]["invariant_violations"] == 0
        assert all(math.isfinite(x) for x in [res["hybrid_agentic_mm"]["pnl_ticks"], res["hybrid_agentic_mm"]["step_sharpe"]])
    finally:
        mm_async.close()

    # Verify full dynamic regime-switch & OOS benchmarks run cleanly with zero violations.
    summary = run_hybrid_regime_switch_benchmark(episodes=1, base_seed=2100)
    assert set(summary.keys()) == {"hybrid_agentic_mm", "adversarial_mm", "pure_as_mm", "naive_mm"}
    assert all(m["total_invariant_violations"] == 0.0 for m in summary.values())

    from amm.hybrid import run_hybrid_oos_benchmark
    oos_summary = run_hybrid_oos_benchmark(episodes=1, base_seed=3100)
    assert set(oos_summary.keys()) == {"hybrid_agentic_mm", "adversarial_mm", "pure_as_mm", "naive_mm"}
    assert all(m["total_invariant_violations"] == 0.0 for m in oos_summary.values())


def test_calibrated_analyst_and_llm_role_reasoner_with_local_http_server(monkeypatch) -> None:
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import json
    import threading
    import pytest
    from amm.llm_reasoner import LLMClientConfig, LLMRoleReasoner

    # 1) Empirical calibration sanity: benign vs flash_crash separation.
    analyst = MarketAnalystAgent()
    benign_tel = WindowTelemetry(1, 1, 100, 100, 0.24, 0.31, 1.25, 0.20, 1.9, 5.5, 2.0, 0, 4, 15.0, 2.0, 8, "adversarial_mm")
    crash_tel = WindowTelemetry(2, 101, 200, 100, 0.54, 0.68, 2.30, 0.36, 4.1, 5.1, 3.0, -3, 9, -20.0, 60.0, 14, "adversarial_mm")
    assert analyst.analyze(benign_tel).regime == "benign"
    assert analyst.analyze(crash_tel).regime == "flash_crash"

    # 2) LLMClientConfig env loading & secret redaction.
    monkeypatch.delenv("AMM_LLM_API_KEY", raising=False)
    with pytest.raises(ValueError):
        LLMClientConfig.from_env()

    secret_val = "sk-super-secret-token-value"
    cfg = LLMClientConfig(api_key=secret_val, base_url="http://127.0.0.1:9999/v1/chat", timeout_seconds=0.5)
    assert secret_val not in repr(cfg)

    # 3) Spin up ephemeral local HTTP server returning fenced JSON (then HTTP 500 on failure mode).
    server_state = {"fail": False}

    class MockLLMHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            if server_state["fail"]:
                self.send_response(500)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            req_body = json.loads(self.rfile.read(length).decode("utf-8"))
            role = json.loads(req_body["messages"][1]["content"])["role"]
            replies = {
                "market_analyst": {"regime": "toxic_informed", "confidence": 0.85, "toxicity_score": 0.7, "rationale": "stub"},
                "strategy_selector": {"strategy_name": "adversarial_mm", "rationale": "stub"},
                "adaptive_parameter": {"gamma_base": 0.075, "toxicity_spread_coeff": 16.0, "vpin_defensive_threshold": 0.55, "vpin_halt_threshold": 0.80, "base_order_qty": 3, "rationale": "stub"},
                "risk_supervisor": {"approved": True, "force_halt": False, "max_inventory_cap": 35, "max_drawdown_cap": 300.0, "veto_reason": None},
            }
            content = f"```json\n{json.dumps(replies[role])}\n```"
            payload = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = HTTPServer(("127.0.0.1", 0), MockLLMHandler)
    port = srv.server_address[1]
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thread.start()
    try:
        llm_cfg = LLMClientConfig(api_key=secret_val, base_url=f"http://127.0.0.1:{port}/v1/chat/completions", timeout_seconds=1.5)
        reasoner = LLMRoleReasoner(llm_cfg)
        mm_llm = HybridAgenticMarketMaker(
            review_interval=25,
            analyst=MarketAnalystAgent(reasoner),
            selector=StrategySelectionAgent(reasoner),
            param_agent=AdaptiveParameterAgent(reasoner),
            risk_supervisor=RiskSupervisorAgent(reasoner),
        )
        res = run_tournament_episode([mm_llm], regime=PRESET_REGIMES["benign"].__class__(name="llm_ok", steps=60), seed=3400)
        assert res["hybrid_agentic_mm"]["invariant_violations"] == 0
        diag = mm_llm.supervisory_diagnostics()
        assert diag["policy_tape_len"] == 2
        assert diag["fallback_count"] == 0
        assert reasoner.stats()["total_calls"] == 8 and reasoner.stats()["failed_calls"] == 0

        # HTTP 500 triggers fail-closed fallback cleanly without breaking trading.
        server_state["fail"] = True
        mm_fail = HybridAgenticMarketMaker(review_interval=25, analyst=MarketAnalystAgent(reasoner))
        res_fail = run_tournament_episode([mm_fail], regime=PRESET_REGIMES["benign"].__class__(name="llm_500", steps=30), seed=3401)
        assert res_fail["hybrid_agentic_mm"]["invariant_violations"] == 0
        assert mm_fail.supervisory_diagnostics()["fallback_count"] == 1
        assert reasoner.stats()["failed_calls"] >= 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_gemini_provider_auto_detection_and_rest_format() -> None:
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import json
    import threading
    from amm.llm_reasoner import LLMClientConfig, LLMRoleReasoner

    # Auto-detects gemini provider & default Gemini model when AQ. key uses default base_url.
    auto_cfg = LLMClientConfig(api_key="AQ.dummy-test-token-value")
    assert auto_cfg.provider == "gemini"
    assert auto_cfg.model == "gemini-2.5-flash"
    assert "generativelanguage.googleapis.com" in auto_cfg.base_url
    assert "AQ.dummy-test-token-value" not in repr(auto_cfg)

    seen_headers: dict[str, str] = {}

    class MockGeminiHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            seen_headers["x-goog-api-key"] = self.headers.get("x-goog-api-key", "")
            seen_headers["path"] = self.path
            length = int(self.headers.get("Content-Length", "0"))
            req_body = json.loads(self.rfile.read(length).decode("utf-8"))
            user_txt = req_body["contents"][0]["parts"][0]["text"]
            role = json.loads(user_txt)["role"]
            assert role == "market_analyst"
            out = {"candidates": [{"content": {"parts": [{"text": json.dumps({"regime": "spoofing", "confidence": 0.9, "toxicity_score": 0.4, "rationale": "gemini_ok"})}]}}]}
            raw = json.dumps(out).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = HTTPServer(("127.0.0.1", 0), MockGeminiHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        cfg = LLMClientConfig(
            api_key="AQ.dummy-test-token-value",
            base_url=f"http://127.0.0.1:{port}/v1beta/models",
            model="gemini-2.5-flash",
            provider="gemini",
        )
        reasoner = LLMRoleReasoner(cfg)
        tel = WindowTelemetry(1, 1, 50, 50, 0.28, 0.35, 2.1, 0.18, 2.5, 4.9, 2.0, 0, 3, 12.0, 5.0, 6, "adversarial_mm")
        assessment = MarketAnalystAgent(reasoner).analyze(tel)
        assert assessment.regime == "spoofing" and assessment.confidence == 0.9
        assert "/gemini-2.5-flash:generateContent?key=AQ.dummy-test-token-value" in seen_headers["path"]
    finally:
        srv.shutdown()
        srv.server_close()

    from amm.hybrid import RegimeAssessment
    # RiskSupervisorAgent accepts max_inventory_cap=0 cleanly when force_halt=True (and null caps).
    class HaltZeroReasoner:
        def infer(self, role: str, telemetry: WindowTelemetry, context: dict[str, Any]) -> dict[str, Any]:
            return {"approved": False, "force_halt": True, "max_inventory_cap": 0, "max_drawdown_cap": None}

    verdict = RiskSupervisorAgent(HaltZeroReasoner()).review(
        tel, RegimeAssessment("flash_crash", 0.9, 1.0, "halt"),
        AdaptiveParameterAgent().propose(tel, RegimeAssessment("flash_crash", 0.9, 1.0, "x"), AgentConfig(), AgentConfig(), PolicyEnvelope()),
        AgentConfig(), PolicyEnvelope(),
    )
    assert verdict.force_halt is True and verdict.approved is False and verdict.max_inventory_cap == 40


def test_batched_llm_supervisor_makes_one_http_call_per_window() -> None:
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import json
    import threading
    from amm.llm_reasoner import BatchedLLMSupervisor, LLMClientConfig, LLMRoleReasoner

    http_calls = {"count": 0}

    class MockBatchedHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            http_calls["count"] += 1
            length = int(self.headers.get("Content-Length", "0"))
            raw_req = json.loads(self.rfile.read(length).decode("utf-8"))
            ctx = json.loads(raw_req["contents"][0]["parts"][0]["text"])["context"]
            assert ctx["q_max"] == 40 and ctx["max_drawdown_ticks"] == 350.0
            assert "current_strategy" in ctx and "gamma_base" in ctx
            bundle = {
                "market_analyst": {"regime": "toxic_informed", "confidence": 0.88, "toxicity_score": 0.72, "rationale": "batch"},
                "strategy_selector": {"strategy_name": "adversarial_mm", "rationale": "batch"},
                "adaptive_parameter": {
                    "gamma_base": 0.075, "toxicity_spread_coeff": 16.5,
                    "vpin_defensive_threshold": 0.54, "vpin_halt_threshold": 0.80,
                    "base_order_qty": 3, "rationale": "batch",
                },
                "risk_supervisor": {"approved": True, "force_halt": False, "max_inventory_cap": 36, "max_drawdown_cap": 320.0, "veto_reason": None},
            }
            payload = json.dumps({"candidates": [{"content": {"parts": [{"text": json.dumps(bundle)}]}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = HTTPServer(("127.0.0.1", 0), MockBatchedHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        reasoner = LLMRoleReasoner(
            LLMClientConfig(
                api_key="AQ.dummy-test-token-value",
                base_url=f"http://127.0.0.1:{port}/v1beta/models",
                provider="gemini",
            )
        )
        batched = BatchedLLMSupervisor(reasoner)
        mm = HybridAgenticMarketMaker(
            review_interval=25,
            analyst=MarketAnalystAgent(batched),
            selector=StrategySelectionAgent(batched),
            param_agent=AdaptiveParameterAgent(batched),
            risk_supervisor=RiskSupervisorAgent(batched),
        )
        res = run_tournament_episode([mm], regime=PRESET_REGIMES["toxic_informed"].__class__(name="batch_ok", steps=60), seed=3500)
        assert res["hybrid_agentic_mm"]["invariant_violations"] == 0
        diag = mm.supervisory_diagnostics()
        assert diag["policy_tape_len"] == 2 and diag["fallback_count"] == 0
        assert http_calls["count"] == 2  # 2 windows => 2 HTTP calls instead of 8!
    finally:
        srv.shutdown()
        srv.server_close()


def test_stage2_tightened_risk_enforcement_and_no_secret_in_traceback() -> None:
    """Verify tightened supervisory caps halt immediately on next tick and HTTPError suppresses ?key= cause."""
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import threading
    import traceback
    import pytest
    from amm.llm_reasoner import LLMClientConfig, LLMRoleReasoner
    from amm.types import L2Level, L2Snapshot

    # 1) Tightened max_drawdown_cap=120.0 (even with force_halt=False) enforces immediate internal RiskGuard halt.
    class TightenOnlyReasoner:
        def infer(self, role: str, telemetry: WindowTelemetry, context: dict[str, Any]) -> dict[str, Any]:
            if role == "market_analyst":
                return {"regime": "flash_crash", "confidence": 0.9, "toxicity_score": 0.9}
            if role == "strategy_selector":
                return {"strategy_name": "defensive_wide_mm"}
            if role == "adaptive_parameter":
                return {"gamma_base": 0.09, "toxicity_spread_coeff": 18.0, "vpin_defensive_threshold": 0.5, "vpin_halt_threshold": 0.78, "base_order_qty": 3}
            return {"approved": True, "force_halt": False, "max_inventory_cap": 15, "max_drawdown_cap": 120.0}

    r = TightenOnlyReasoner()
    mm = HybridAgenticMarketMaker(
        review_interval=10,
        analyst=MarketAnalystAgent(r),
        selector=StrategySelectionAgent(r),
        param_agent=AdaptiveParameterAgent(r),
        risk_supervisor=RiskSupervisorAgent(r),
    )
    snap = L2Snapshot(1, (L2Level(999, 5, 1),), (L2Level(1001, 5, 1),), 1000, 0.01, 1.0)
    for t in range(1, 11):
        mm.on_step(snap, (), (), inventory=0, equity_ticks=0.0, drawdown_ticks=10.0, cancel_to_trade_ratio=1.0)
    # Next step has drawdown=130.0 < base 350.0, but >= tightened 120.0 -> internal RiskGuard MUST halt!
    halted = mm.on_step(snap, (), (), inventory=0, equity_ticks=-130.0, drawdown_ticks=130.0, cancel_to_trade_ratio=1.0)
    assert halted.reason == "risk_kill_switch" and halted.bid_ticks is None and halted.ask_ticks is None

    # 2) Failed Gemini HTTP request suppresses ?key= inside chained __cause__ / traceback.
    class Fail500(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return
        def do_POST(self) -> None:
            self.send_response(500)
            self.end_headers()

    srv = HTTPServer(("127.0.0.1", 0), Fail500)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        secret = "AQ.dummy-secret-must-not-leak-in-trace"
        lr = LLMRoleReasoner(LLMClientConfig(api_key=secret, base_url=f"http://127.0.0.1:{srv.server_address[1]}/models", provider="gemini"))
        with pytest.raises(RuntimeError) as exc_info:
            lr.infer("market_analyst", WindowTelemetry(1, 1, 10, 10, 0.2, 0.2, 1.0, 0.1, 0.0, 1.0, 2.0, 0, 0, 0.0, 0.0, 0, "adversarial_mm"), {})
        assert exc_info.value.__cause__ is None
        assert secret not in "".join(traceback.format_exception(exc_info.value))
    finally:
        srv.shutdown()
        srv.server_close()


def test_stage3_orchestrator_conflict_resolution_naive_mm_learning_freeze_and_decision_log(tmp_path) -> None:
    """Verify 7-phase AgentOrchestrator, naive_mm quoting, conflict resolution, freeze_learning, and log export."""
    import json
    from amm.orchestrator import resolve_agent_conflicts
    from amm.types import L2Level, L2Snapshot

    # 1) Conflict resolution blocks unprotected naive_mm/pure_as_mm under high-confidence flash_crash.
    from amm.hybrid import RegimeAssessment
    prop = AdaptiveParameterAgent().propose(
        WindowTelemetry(1, 1, 50, 50, 0.55, 0.70, 2.3, 0.35, 4.0, 5.0, 2.0, 0, 5, -10.0, 40.0, 5, "adversarial_mm"),
        RegimeAssessment("flash_crash", 0.90, 0.9, "stress"),
        AgentConfig(),
        AgentConfig(),
        PolicyEnvelope(),
    )
    from amm.hybrid import RiskSupervisionVerdict
    verdict = RiskSupervisionVerdict(approved=True, force_halt=False, max_inventory_cap=2, max_drawdown_cap=200.0)
    strat_resolved, prop_resolved, conflict_note = resolve_agent_conflicts(
        assessment=RegimeAssessment("flash_crash", 0.90, 0.9, "stress"),
        proposed_strategy="naive_mm",
        current_strategy="adversarial_mm",
        proposal=prop,
        verdict=verdict,
        base_config=AgentConfig(),
    )
    assert strat_resolved == "defensive_wide_mm"
    assert prop_resolved.base_order_qty <= 2
    assert conflict_note is not None and "blocked_naive_mm_during_flash_crash" in conflict_note

    # 2) Orchestrator selects naive_mm when calm reasoner asks for it, logs structured decisions, and fires learner_hook.
    learned_events: list[tuple[str, str]] = []

    class CalmNaiveReasoner:
        def infer(self, role: str, telemetry: WindowTelemetry, context: dict[str, Any]) -> dict[str, Any]:
            if role == "market_analyst":
                return {"regime": "benign", "confidence": 0.92, "toxicity_score": 0.15}
            if role == "strategy_selector":
                return {"strategy_name": "naive_mm", "rationale": "calm_fixed_capture"}
            if role == "adaptive_parameter":
                return {"gamma_base": 0.06, "toxicity_spread_coeff": 12.0, "vpin_defensive_threshold": 0.60, "vpin_halt_threshold": 0.84, "base_order_qty": 4}
            return {"approved": True, "force_halt": False, "max_inventory_cap": 40, "max_drawdown_cap": 350.0}

    cr = CalmNaiveReasoner()
    mm = HybridAgenticMarketMaker(
        review_interval=20,
        analyst=MarketAnalystAgent(cr),
        selector=StrategySelectionAgent(cr),
        param_agent=AdaptiveParameterAgent(cr),
        risk_supervisor=RiskSupervisorAgent(cr),
        freeze_learning=False,
        learner_hook=lambda prev_tel, prev_reg, prev_strat, curr_tel: learned_events.append((prev_reg, prev_strat)),
    )
    snap = L2Snapshot(1, (L2Level(999, 5, 1),), (L2Level(1001, 5, 1),), 1000, 0.01, 1.0)
    for t in range(1, 45):
        q = mm.on_step(snap, (), (), inventory=0, equity_ticks=float(t), drawdown_ticks=0.0, cancel_to_trade_ratio=1.0)
    assert q.reason == "hybrid_naive"
    diag = mm.supervisory_diagnostics()
    assert len(diag["decision_log"]) == 2
    assert len(learned_events) == 1 and learned_events[0] == ("benign", "naive_mm")
    assert "benign:naive_mm" in diag["regime_performance"]

    log_path = tmp_path / "agent_decision_log.json"
    mm.export_decision_log(log_path)
    loaded = json.loads(log_path.read_text(encoding="utf-8"))
    assert len(loaded["decisions"]) == 2 and loaded["decisions"][0]["applied_strategy"] == "naive_mm"

    # 3) freeze_learning=True prevents learner_hook from firing during evaluation runs.
    frozen_events: list[str] = []
    mm_eval = HybridAgenticMarketMaker(
        review_interval=20,
        freeze_learning=True,
        learner_hook=lambda *_args: frozen_events.append("mutated"),
    )
    for t in range(1, 45):
        mm_eval.on_step(snap, (), (), inventory=0, equity_ticks=0.0, drawdown_ticks=0.0, cancel_to_trade_ratio=1.0)
    assert frozen_events == []
