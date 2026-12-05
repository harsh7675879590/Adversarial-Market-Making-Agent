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
    """Write a clean, tear-sheet style HTML benchmark report."""
    rows_html: list[str] = []
    tab_buttons: list[str] = ["<button class='tab active' data-filter='all'>All</button>"]

    adv_metrics: list[AgentMetrics] = []
    total_violations = 0
    for regime, metrics in results.items():
        safe_regime = html.escape(regime)
        tab_buttons.append(f"<button class='tab' data-filter='{safe_regime}'>{safe_regime}</button>")
        for m in metrics:
            total_violations += m.invariant_violations
            if m.agent_id == "adversarial_mm":
                adv_metrics.append(m)

            is_primary = m.agent_id == "adversarial_mm"
            row_cls = "ours" if is_primary else ""
            pnl_cls = "pos" if m.mean_pnl_ticks >= 0 else "neg"
            mk_cls = "pos" if m.mean_adverse_markout_5 >= 0 else "neg"
            inv_status = (
                "<span class='status-ok'>PASS</span>"
                if m.invariant_violations == 0
                else f"<span class='status-bad'>{m.invariant_violations} FAIL</span>"
            )
            rows_html.append(
                f"<tr class='{row_cls}' data-regime='{safe_regime}'>"
                f"<td class='col-regime'>{safe_regime}</td>"
                f"<td class='col-agent'>{html.escape(m.agent_id)}</td>"
                f"<td class='{pnl_cls}'>{m.mean_pnl_ticks:+.1f} <span class='ci'>(&plusmn;{m.ci95_pnl_ticks:.1f})</span></td>"
                f"<td>{m.mean_step_sharpe:.2f}</td>"
                f"<td>{m.mean_max_drawdown_ticks:.1f}</td>"
                f"<td>{m.max_abs_inventory}</td>"
                f"<td class='{mk_cls}'>{m.mean_adverse_markout_5:+.2f}</td>"
                f"<td>{m.p99_latency_us:.1f} &mu;s</td>"
                f"<td>{inv_status}</td>"
                f"</tr>"
            )

    if adv_metrics:
        avg_pnl = sum(m.mean_pnl_ticks for m in adv_metrics) / len(adv_metrics)
        peak_sharpe = max(m.mean_step_sharpe for m in adv_metrics)
        worst_dd = max(m.mean_max_drawdown_ticks for m in adv_metrics)
        max_p99 = max(m.p99_latency_us for m in adv_metrics)
    else:
        avg_pnl = peak_sharpe = worst_dd = max_p99 = 0.0

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    # Escape '</' so embedded JSON cannot break out of <script> context.
    trace_json = json.dumps(trace_rows).replace("</", "<\\/")
    viol_cls = "status-ok" if total_violations == 0 else "status-bad"
    viol_text = "0 violations" if total_violations == 0 else f"{total_violations} violations"

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Problem 3 — Adversarial Market-Making Tear Sheet</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
      background: #fafaf9;
      color: #1c1917;
      margin: 0;
      padding: 40px 24px 64px;
      line-height: 1.5;
    }}
    .page {{
      max-width: 980px;
      margin: 0 auto;
      background: #ffffff;
      border: 1px solid #e7e5e4;
      border-top: 3px solid #1c1917;
      padding: 32px 36px 36px;
    }}
    .doc-header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: baseline;
      gap: 12px;
      padding-bottom: 16px;
      border-bottom: 1px solid #e7e5e4;
    }}
    h1 {{
      font-size: 20px;
      font-weight: 600;
      margin: 0;
      letter-spacing: -0.015em;
    }}
    .doc-meta {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12px;
      color: #78716c;
    }}
    .summary-strip {{
      display: flex;
      flex-wrap: wrap;
      gap: 28px;
      padding: 14px 0;
      border-bottom: 1px solid #e7e5e4;
      margin-bottom: 28px;
      font-size: 13px;
    }}
    .stat-label {{
      color: #78716c;
      margin-right: 6px;
    }}
    .stat-val {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-weight: 600;
      color: #1c1917;
    }}
    .section-head {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-end;
      gap: 12px;
      margin-bottom: 10px;
    }}
    h2 {{
      font-size: 14px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: #44403c;
      margin: 0;
    }}
    .tabs {{
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
    }}
    .tab {{
      background: none;
      border: none;
      border-bottom: 2px solid transparent;
      padding: 4px 2px;
      font-size: 12.5px;
      color: #78716c;
      cursor: pointer;
    }}
    .tab:hover {{ color: #1c1917; }}
    .tab.active {{
      color: #1c1917;
      font-weight: 600;
      border-bottom-color: #1c1917;
    }}
    .table-scroll {{ overflow-x: auto; margin-bottom: 34px; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
      font-variant-numeric: tabular-nums;
    }}
    th {{
      font-size: 11px;
      font-weight: 600;
      color: #57534e;
      text-align: right;
      padding: 9px 10px;
      border-top: 1px solid #1c1917;
      border-bottom: 1px solid #1c1917;
      white-space: nowrap;
    }}
    td {{
      padding: 8px 10px;
      border-bottom: 1px solid #f0efed;
      text-align: right;
      white-space: nowrap;
    }}
    th:nth-child(1), td:nth-child(1),
    th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
    tbody tr:hover {{ background: #fafaf9; }}
    tr.ours {{ background: #f8fafc; }}
    tr.ours td.col-agent {{
      font-weight: 600;
      color: #0f172a;
      border-left: 2px solid #1e3a8a;
    }}
    .col-regime {{ color: #57534e; }}
    .ci {{ color: #a8a29e; font-size: 12px; font-weight: 400; }}
    .pos {{ color: #166534; }}
    .neg {{ color: #991b1b; }}
    .status-ok, .status-bad {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 11.5px;
      font-weight: 600;
    }}
    .status-ok {{ color: #166534; }}
    .status-bad {{ color: #991b1b; }}
    .chart-caption {{
      font-size: 12.5px;
      color: #78716c;
      margin: 4px 0 12px;
    }}
    canvas {{
      width: 100%;
      height: 290px;
      display: block;
      border: 1px solid #e7e5e4;
      background: #ffffff;
    }}
    .readout {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 11.5px;
      color: #57534e;
      margin-top: 8px;
      min-height: 18px;
    }}
    footer {{
      margin-top: 28px;
      padding-top: 12px;
      border-top: 1px solid #e7e5e4;
      font-size: 12px;
      color: #78716c;
    }}
  </style>
</head>
<body>
  <main class="page">
    <header class="doc-header">
      <h1>Problem 3 &mdash; Adversarial Market-Making Tear Sheet</h1>
      <div class="doc-meta">{html.escape(generated_at)} &middot; seed={seed} &middot; n={episodes}/regime</div>
    </header>

    <div class="summary-strip">
      <div><span class="stat-label">Mean PnL (ours):</span><span class="stat-val">{avg_pnl:+.1f} ticks</span></div>
      <div><span class="stat-label">Peak Step Sharpe:</span><span class="stat-val">{peak_sharpe:.2f}</span></div>
      <div><span class="stat-label">Worst Mean DD:</span><span class="stat-val">{worst_dd:.1f} ticks</span></div>
      <div><span class="stat-label">Max p99 Latency:</span><span class="stat-val">{max_p99:.1f} &mu;s</span></div>
      <div><span class="stat-label">Invariants:</span><span class="stat-val {viol_cls}">{viol_text}</span></div>
    </div>

    <div class="section-head">
      <h2>Tournament &amp; Stress Summary</h2>
      <div class="tabs" id="regimeFilters">{"".join(tab_buttons)}</div>
    </div>
    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th>Regime</th>
            <th>Strategy</th>
            <th>Mean PnL (&plusmn;95% CI)</th>
            <th>Step Sharpe</th>
            <th>Max DD</th>
            <th>Max |Q|</th>
            <th>5-Step Markout</th>
            <th>p99 Latency</th>
            <th>Audit</th>
          </tr>
        </thead>
        <tbody id="benchBody">{"".join(rows_html)}</tbody>
      </table>
    </div>

    <div class="section-head">
      <h2>Toxic Regime Sample Trace (Seed {seed + 777})</h2>
    </div>
    <p class="chart-caption">Top panel: VPIN [0..1] with 0.58 defensive threshold. Bottom panel: Inventory position [-40..+40].</p>
    <canvas id="telemetryChart" width="908" height="290"></canvas>
    <div class="readout" id="chartReadout">Move cursor across plot to inspect step telemetry.</div>

    <footer>
      Shared price-time priority LOB &middot; tick=0.01 &middot; maker rebate -0.5 bps &middot; taker fee 2.0 bps &middot; Q_max=40 &middot; drawdown halt=350 ticks.
    </footer>
  </main>

  <script>
    const tabs = document.querySelectorAll('#regimeFilters .tab');
    const rows = document.querySelectorAll('#benchBody tr');
    tabs.forEach(btn => {{
      btn.addEventListener('click', () => {{
        tabs.forEach(t => t.classList.remove('active'));
        btn.classList.add('active');
        const f = btn.dataset.filter;
        rows.forEach(r => {{
          r.style.display = (f === 'all' || r.dataset.regime === f) ? '' : 'none';
        }});
      }});
    }});

    const trace = {trace_json};
    const canvas = document.getElementById('telemetryChart');
    const readout = document.getElementById('chartReadout');
    const ctx = canvas.getContext('2d');
    const W = canvas.width, H = canvas.height;
    const padL = 48, padR = 16;

    const drawPanel = (yTop, pH, vals, minV, maxV, color, yTicks, refLine, title) => {{
      const plotW = W - padL - padR;
      ctx.strokeStyle = '#f0efed';
      ctx.lineWidth = 1;
      ctx.font = '10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      yTicks.forEach(tv => {{
        const y = yTop + (1 - (tv - minV) / (maxV - minV)) * pH;
        ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
        ctx.fillStyle = '#78716c';
        ctx.textAlign = 'right';
        ctx.fillText(String(tv), padL - 7, y + 3.5);
      }});

      if (refLine !== null) {{
        const yRef = yTop + (1 - (refLine - minV) / (maxV - minV)) * pH;
        ctx.save();
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = '#a8a29e';
        ctx.beginPath(); ctx.moveTo(padL, yRef); ctx.lineTo(W - padR, yRef); ctx.stroke();
        ctx.restore();
      }}

      ctx.strokeStyle = '#d6d3d1';
      ctx.beginPath(); ctx.moveTo(padL, yTop); ctx.lineTo(padL, yTop + pH); ctx.lineTo(W - padR, yTop + pH); ctx.stroke();

      ctx.fillStyle = '#44403c';
      ctx.textAlign = 'left';
      ctx.fillText(title, padL + 6, yTop + 12);

      if (vals.length > 1) {{
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        vals.forEach((v, i) => {{
          const x = padL + (i / (vals.length - 1)) * plotW;
          const y = yTop + (1 - (v - minV) / Math.max(1e-6, maxV - minV)) * pH;
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }});
        ctx.stroke();
      }}
    }};

    const renderChart = (hoverIdx = null) => {{
      ctx.clearRect(0, 0, W, H);
      if (trace.length < 2) return;
      drawPanel(16, 108, trace.map(r => r.vpin), 0, 1, '#b45309', [0, 0.5, 1.0], 0.58, 'VPIN');
      drawPanel(152, 114, trace.map(r => r.inventory), -40, 40, '#1e3a8a', [-40, 0, 40], 0, 'Inventory (lots)');

      if (hoverIdx !== null && trace[hoverIdx]) {{
        const x = padL + (hoverIdx / (trace.length - 1)) * (W - padL - padR);
        ctx.strokeStyle = '#78716c';
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(x, 16); ctx.lineTo(x, 266); ctx.stroke();
      }}
    }};

    renderChart();
    canvas.addEventListener('mousemove', (e) => {{
      if (trace.length < 2) return;
      const rect = canvas.getBoundingClientRect();
      const x = (e.clientX - rect.left) * (W / rect.width);
      const frac = Math.max(0, Math.min(1, (x - padL) / (W - padL - padR)));
      const idx = Math.round(frac * (trace.length - 1));
      const pt = trace[idx];
      if (pt) {{
        renderChart(idx);
        readout.textContent = `t=${{pt.t}}  |  VPIN=${{pt.vpin.toFixed(3)}}  |  inv=${{pt.inventory > 0 ? '+' : ''}}${{pt.inventory}}  |  equity=${{pt.equity >= 0 ? '+' : ''}}${{pt.equity.toFixed(1)}} ticks`;
      }}
    }});
    canvas.addEventListener('mouseleave', () => {{
      renderChart(null);
      readout.textContent = 'Move cursor across plot to inspect step telemetry.';
    }});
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
