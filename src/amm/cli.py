"""One-command CLI entrypoint for benchmarking, tournament evaluation, and report generation."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import time

from amm.adversaries import PRESET_REGIMES
from amm.lob import LimitOrderBook
from amm.simulator import EVAL_BASE_SEED, AgentMetrics, evaluate_suite
from amm.strategy import AdversarialMarketMaker
from amm.types import AgentConfig, MarketConfig, Side


def _render_html_report(
    results: dict[str, list[AgentMetrics]],
    trace_rows: list[dict[str, float]],
    out_path: Path,
    *,
    seed: int = EVAL_BASE_SEED,
    episodes: int = 8,
) -> None:
    """Write a self-contained HTML dashboard with PnL/VPIN/Inventory visualizations."""
    rows_html = []
    for regime, metrics in results.items():
        for m in metrics:
            badge = (
                "<span class='badge ok'>PASS</span>"
                if m.invariant_violations == 0
                else f"<span class='badge fail'>{m.invariant_violations}</span>"
            )
            rows_html.append(
                f"<tr>"
                f"<td>{html.escape(regime)}</td>"
                f"<td><strong>{html.escape(m.agent_id)}</strong></td>"
                f"<td>{m.mean_pnl_ticks:+.1f} ± {m.ci95_pnl_ticks:.1f}</td>"
                f"<td>{m.mean_step_sharpe:.2f}</td>"
                f"<td>{m.mean_max_drawdown_ticks:.1f}</td>"
                f"<td>{m.max_abs_inventory}</td>"
                f"<td>{m.mean_adverse_markout_5:+.2f}</td>"
                f"<td>{m.p99_latency_us:.1f} us</td>"
                f"<td>{badge}</td>"
                f"</tr>"
            )

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    # Escape '</' so embedded JSON cannot break out of <script> context.
    trace_json = json.dumps(trace_rows).replace("</", "<\\/")
    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Adversarial Market-Making Agent — Benchmark Report</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background:#0f172a; color:#e2e8f0; margin:24px; }}
    h1, h2 {{ color:#f8fafc; }}
    .meta {{ color:#94a3b8; font-size:13px; margin-top:-8px; margin-bottom:18px; }}
    .card {{ background:#1e293b; border:1px solid #334155; border-radius:10px; padding:16px; margin-bottom:20px; }}
    table {{ width:100%; border-collapse:collapse; font-size:14px; }}
    th, td {{ padding:8px 10px; border-bottom:1px solid #334155; text-align:right; }}
    th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align:left; }}
    th {{ color:#94a3b8; font-weight:600; }}
    .badge {{ padding:2px 8px; border-radius:999px; font-size:12px; font-weight:600; }}
    .ok {{ background:#064e3b; color:#6ee7b7; }}
    .fail {{ background:#7f1d1d; color:#fca5a5; }}
    canvas {{ width:100%; height:220px; background:#0b1220; border-radius:8px; }}
  </style>
</head>
<body>
  <h1>Adversarial Market-Making Agent — Evaluation Dashboard</h1>
  <p class="meta">Generated: {html.escape(generated_at)} &middot; Base Seed: {seed} &middot; Episodes/Regime: {episodes}</p>
  <div class="card">
    <h2>Head-to-Head Tournament &amp; Stress Regime Benchmarks</h2>
    <table>
      <thead>
        <tr>
          <th>Regime</th><th>Agent</th><th>Mean PnL (ticks)</th><th>Step Sharpe</th>
          <th>Max DD (ticks)</th><th>Max |Inv|</th><th>5-Step Markout</th>
          <th>p99 Latency</th><th>Invariants</th>
        </tr>
      </thead>
      <tbody>{"".join(rows_html)}</tbody>
    </table>
  </div>
  <div class="card">
    <h2>Sample Toxic Regime Telemetry (VPIN &amp; Inventory Trajectory)</h2>
    <canvas id="telemetryChart" width="1000" height="220"></canvas>
  </div>
  <script>
    const trace = {trace_json};
    const canvas = document.getElementById('telemetryChart');
    const ctx = canvas.getContext('2d');
    const w = canvas.width, h = canvas.height, pad = 24;
    if (trace.length > 1) {{
      const drawSeries = (vals, color, minV, maxV) => {{
        ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath();
        vals.forEach((v, i) => {{
          const x = pad + (i / (vals.length - 1)) * (w - 2 * pad);
          const y = h - pad - ((v - minV) / Math.max(1e-6, maxV - minV)) * (h - 2 * pad);
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }});
        ctx.stroke();
      }};
      const vpins = trace.map(r => r.vpin);
      const invs = trace.map(r => r.inventory);
      drawSeries(vpins, '#f59e0b', 0, 1);
      drawSeries(invs, '#38bdf8', -45, 45);
      ctx.fillStyle = '#f59e0b'; ctx.fillText('Amber: VPIN [0..1]', pad, 16);
      ctx.fillStyle = '#38bdf8'; ctx.fillText('Blue: Inventory [-45..+45]', pad + 160, 16);
    }}
  </script>
</body>
</html>"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc, encoding="utf-8")


def _sample_trace(seed: int = 777) -> list[dict[str, float]]:
    """Capture step-level telemetry from a toxic_informed episode for dashboard plotting."""
    from amm.adversaries import AdversarialFlowEngine
    from amm.risk import RiskGuard

    mcfg = MarketConfig()
    acfg = AgentConfig()
    regime = PRESET_REGIMES["toxic_informed"]
    lob = LimitOrderBook(mcfg)
    flow = AdversarialFlowEngine(regime, seed=seed, initial_mid_ticks=mcfg.initial_mid_ticks)
    strat = AdversarialMarketMaker(acfg)
    guard = RiskGuard(acfg)
    flow.replenish_outer_liquidity(lob, 0)

    recent_trades = []
    recent_fills = []
    peak_eq = 0.0
    rows: list[dict[str, float]] = []

    for t in range(1, min(400, regime.steps) + 1):
        flow.step_fundamental()
        flow.replenish_outer_liquidity(lob, t)
        snap = lob.snapshot(t)
        mid = snap.mid_ticks or float(mcfg.initial_mid_ticks)
        ledger = lob.get_ledger(strat.agent_id)
        eq = ledger.equity_ticks(mid)
        peak_eq = max(peak_eq, eq)
        dd = max(0.0, peak_eq - eq)
        c2t = lob.cancelled_orders_count / float(max(1, lob.trade_count))

        raw = strat.on_step(snap, tuple(recent_trades), tuple(recent_fills), ledger.inventory, eq, dd, c2t)
        intent = guard.sanitize(
            raw,
            ledger.inventory,
            mid,
            dd,
            best_bid=snap.best_bid,
            best_ask=snap.best_ask,
        )
        recent_fills.clear()
        lob.cancel_agent_orders(strat.agent_id)

        if intent.bid_ticks is not None and intent.bid_qty > 0:
            _, _, fills = lob.submit_order(strat.agent_id, Side.BID, intent.bid_qty, intent.bid_ticks, t)
            recent_fills.extend(fills.get(strat.agent_id, []))
        if intent.ask_ticks is not None and intent.ask_qty > 0:
            _, _, fills = lob.submit_order(strat.agent_id, Side.ASK, intent.ask_qty, intent.ask_ticks, t)
            recent_fills.extend(fills.get(strat.agent_id, []))

        recent_trades = flow.step_adversaries(lob, t)
        for tr in recent_trades:
            if tr.maker_id == strat.agent_id:
                from amm.types import Fill

                recent_fills.append(
                    Fill(
                        timestamp=t,
                        order_id=tr.maker_order_id,
                        side=tr.aggressor_side.opposite,
                        price_ticks=tr.price_ticks,
                        qty=tr.qty,
                        is_maker=True,
                        fee_ticks=0.0,
                    )
                )

        if t % 2 == 0:
            rows.append(
                {
                    "t": float(t),
                    "vpin": float(intent.telemetry.get("vpin", 0.0)),
                    "inventory": float(lob.get_ledger(strat.agent_id).inventory),
                    "equity": float(round(eq, 2)),
                }
            )
    return rows


# Needed for _sample_trace Side import cleanly at module level
from amm.types import Side  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Adversarial Market-Making Agent Evaluator")
    parser.add_argument("--episodes", type=int, default=8, help="Episodes per market regime")
    parser.add_argument("--seed", type=int, default=EVAL_BASE_SEED, help="Deterministic eval base seed (disjoint from TUNE_SEEDS)")
    parser.add_argument("--report-dir", type=Path, default=Path("reports"), help="Directory for JSON/HTML artifacts")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    results = evaluate_suite(episodes_per_regime=args.episodes, base_seed=args.seed, include_oos=True)
    elapsed = time.perf_counter() - t0

    print("\n=== Adversarial Market-Making Agent: Benchmark & Tournament Results ===")
    header = (
        f"{'Regime':<18} {'Agent':<16} {'MeanPnL±CI95':>16} {'StepShp':>8} "
        f"{'MaxDD':>8} {'Max|Q|':>7} {'Markout5':>9} {'p99(us)':>9} {'InvViol':>8}"
    )
    print(header)
    print("-" * len(header))

    total_violations = 0
    json_payload: dict[str, list[dict]] = {}
    for regime, metrics in results.items():
        json_payload[regime] = []
        for m in metrics:
            total_violations += m.invariant_violations
            json_payload[regime].append(asdict(m))
            pnl_ci = f"{m.mean_pnl_ticks:+.1f}±{m.ci95_pnl_ticks:.1f}"
            print(
                f"{regime:<18} {m.agent_id:<16} {pnl_ci:>16} {m.mean_step_sharpe:>8.2f} "
                f"{m.mean_max_drawdown_ticks:>8.1f} {m.max_abs_inventory:>7d} "
                f"{m.mean_adverse_markout_5:>+9.2f} {m.p99_latency_us:>9.1f} {m.invariant_violations:>8d}"
            )

    args.report_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.report_dir / "benchmark_results.json"
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    html_path = args.report_dir / "benchmark_report.html"
    _render_html_report(
        results,
        _sample_trace(seed=args.seed + 777),
        html_path,
        seed=args.seed,
        episodes=args.episodes,
    )

    print(f"\nCompleted in {elapsed:.2f}s | Total invariant violations: {total_violations}")
    print(f"Artifacts written: {json_path}, {html_path}")
    return 0 if total_violations == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
