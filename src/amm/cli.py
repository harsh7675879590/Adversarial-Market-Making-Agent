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
    rows_html: list[str] = []
    regime_pills: list[str] = ["<button class='pill active' data-filter='all'>All regimes</button>"]

    adv_metrics: list[AgentMetrics] = []
    total_violations = 0
    for regime, metrics in results.items():
        safe_regime = html.escape(regime)
        regime_pills.append(f"<button class='pill' data-filter='{safe_regime}'>{safe_regime}</button>")
        for m in metrics:
            total_violations += m.invariant_violations
            if m.agent_id == "adversarial_mm":
                adv_metrics.append(m)

            is_primary = m.agent_id == "adversarial_mm"
            row_cls = "row-primary" if is_primary else ""
            pnl_cls = "num-pos" if m.mean_pnl_ticks >= 0 else "num-neg"
            mk_cls = "num-pos" if m.mean_adverse_markout_5 >= 0 else "num-neg"
            dot = "<span class='dot'></span>" if is_primary else "<span class='dot muted'></span>"
            badge = (
                "<span class='badge ok'>PASS</span>"
                if m.invariant_violations == 0
                else f"<span class='badge fail'>{m.invariant_violations} viol</span>"
            )
            rows_html.append(
                f"<tr class='{row_cls}' data-regime='{safe_regime}'>"
                f"<td class='regime-cell'>{safe_regime}</td>"
                f"<td class='agent-cell'>{dot}<span>{html.escape(m.agent_id)}</span></td>"
                f"<td class='{pnl_cls}'>{m.mean_pnl_ticks:+.1f} <span class='ci'>± {m.ci95_pnl_ticks:.1f}</span></td>"
                f"<td>{m.mean_step_sharpe:.2f}</td>"
                f"<td>{m.mean_max_drawdown_ticks:.1f}</td>"
                f"<td>{m.max_abs_inventory}</td>"
                f"<td class='{mk_cls}'>{m.mean_adverse_markout_5:+.2f}</td>"
                f"<td>{m.p99_latency_us:.1f} us</td>"
                f"<td>{badge}</td>"
                f"</tr>"
            )

    if adv_metrics:
        avg_pnl = sum(m.mean_pnl_ticks for m in adv_metrics) / len(adv_metrics)
        peak_sharpe = max(m.mean_step_sharpe for m in adv_metrics)
        worst_dd = max(m.mean_max_drawdown_ticks for m in adv_metrics)
        max_p99 = max(m.p99_latency_us for m in adv_metrics)
    else:
        avg_pnl = peak_sharpe = worst_dd = max_p99 = 0.0

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    # Escape '</' so embedded JSON cannot break out of <script> context.
    trace_json = json.dumps(trace_rows).replace("</", "<\\/")
    inv_status_cls = "kpi-ok" if total_violations == 0 else "kpi-bad"
    inv_label = "0 violations" if total_violations == 0 else f"{total_violations} violations"

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Adversarial Market-Making Agent — Evaluation Report</title>
  <style>
    :root {{
      --bg: #f6f7f9;
      --surface: #ffffff;
      --surface-alt: #f9fafb;
      --border: #e4e7ec;
      --ink: #101828;
      --muted: #667085;
      --accent: #1d4ed8;
      --accent-soft: #eff4ff;
      --pos: #15803d;
      --pos-soft: #ecfdf3;
      --neg: #b91c1c;
      --amber: #d97706;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: var(--bg);
      color: var(--ink);
      margin: 0;
      padding: 32px 24px 48px;
      line-height: 1.45;
      -webkit-font-smoothing: antialiased;
    }}
    .wrap {{ max-width: 1120px; margin: 0 auto; }}
    header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-end;
      gap: 12px;
      margin-bottom: 24px;
    }}
    .eyebrow {{
      font-size: 12px;
      font-weight: 600;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: var(--accent);
      margin: 0 0 4px;
    }}
    h1 {{ font-size: 24px; font-weight: 650; margin: 0; letter-spacing: -0.02em; }}
    .meta {{
      font-size: 13px;
      color: var(--muted);
      background: var(--surface);
      border: 1px solid var(--border);
      padding: 6px 12px;
      border-radius: 8px;
      font-variant-numeric: tabular-nums;
    }}
    .kpis {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 14px;
      margin-bottom: 20px;
    }}
    .kpi {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px 18px;
      box-shadow: 0 1px 2px rgba(16, 24, 40, 0.03);
    }}
    .kpi-label {{ font-size: 12px; color: var(--muted); font-weight: 500; margin-bottom: 6px; }}
    .kpi-val {{ font-size: 22px; font-weight: 650; letter-spacing: -0.02em; font-variant-numeric: tabular-nums; }}
    .kpi-sub {{ font-size: 12px; color: var(--muted); margin-top: 4px; }}
    .kpi-ok {{ color: var(--pos); }}
    .kpi-bad {{ color: var(--neg); }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px 22px;
      margin-bottom: 20px;
      box-shadow: 0 1px 2px rgba(16, 24, 40, 0.03);
    }}
    .card-head {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 16px;
    }}
    h2 {{ font-size: 16px; font-weight: 600; margin: 0; letter-spacing: -0.01em; }}
    .subhead {{ font-size: 13px; color: var(--muted); margin: 2px 0 0; }}
    .pills {{ display: flex; flex-wrap: wrap; gap: 6px; }}
    .pill {{
      border: 1px solid var(--border);
      background: var(--surface-alt);
      color: var(--muted);
      font-size: 12px;
      font-weight: 500;
      padding: 5px 10px;
      border-radius: 999px;
      cursor: pointer;
      transition: all 0.12s ease;
    }}
    .pill:hover {{ color: var(--ink); border-color: #cfd5df; }}
    .pill.active {{
      background: var(--ink);
      color: #ffffff;
      border-color: var(--ink);
    }}
    .table-wrap {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; font-variant-numeric: tabular-nums; }}
    th {{
      font-size: 11.5px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
      padding: 10px 12px;
      border-bottom: 1px solid var(--border);
      text-align: right;
      white-space: nowrap;
    }}
    td {{
      padding: 11px 12px;
      border-bottom: 1px solid #f0f2f5;
      text-align: right;
      white-space: nowrap;
    }}
    th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
    tbody tr:hover {{ background: #fafbfc; }}
    tr.row-primary {{ background: var(--accent-soft); }}
    tr.row-primary:hover {{ background: #e6eeff; }}
    .regime-cell {{ color: var(--muted); font-weight: 500; }}
    .agent-cell {{ display: flex; align-items: center; gap: 8px; font-weight: 500; }}
    tr.row-primary .agent-cell {{ font-weight: 650; color: var(--ink); }}
    .dot {{ width: 7px; height: 7px; border-radius: 50%; background: var(--accent); display: inline-block; }}
    .dot.muted {{ background: #cbd5e1; }}
    .ci {{ color: var(--muted); font-size: 12px; font-weight: 400; }}
    .num-pos {{ color: var(--pos); font-weight: 600; }}
    .num-neg {{ color: var(--neg); font-weight: 600; }}
    .badge {{ display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 11.5px; font-weight: 600; }}
    .ok {{ background: var(--pos-soft); color: var(--pos); }}
    .fail {{ background: #fef2f2; color: var(--neg); }}
    .legend {{ display: flex; flex-wrap: wrap; gap: 16px; font-size: 12.5px; color: var(--muted); align-items: center; }}
    .legend span {{ display: inline-flex; align-items: center; gap: 6px; }}
    .swatch {{ width: 12px; height: 3px; border-radius: 2px; display: inline-block; }}
    .chart-box {{ position: relative; }}
    canvas {{
      width: 100%;
      height: 270px;
      display: block;
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
    }}
    .readout {{
      margin-top: 8px;
      font-size: 12.5px;
      color: var(--muted);
      font-variant-numeric: tabular-nums;
      min-height: 18px;
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <p class="eyebrow">Yubi Engineering Challenge · Problem 3</p>
        <h1>Adversarial Market-Making Evaluation</h1>
      </div>
      <div class="meta">Generated {html.escape(generated_at)} &middot; Seed {seed} &middot; {episodes} episodes/regime</div>
    </header>

    <section class="kpis">
      <div class="kpi">
        <div class="kpi-label">Avg Mean PnL (Adversarial MM)</div>
        <div class="kpi-val">{avg_pnl:+.1f} ticks</div>
        <div class="kpi-sub">Across all {len(results)} market regimes</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Peak Step Sharpe</div>
        <div class="kpi-val">{peak_sharpe:.2f}</div>
        <div class="kpi-sub">Risk-adjusted spread capture</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Worst Mean Drawdown</div>
        <div class="kpi-val">{worst_dd:.1f} ticks</div>
        <div class="kpi-sub">Kill-switch cap at 350.0 ticks</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Safety &amp; Accounting Invariants</div>
        <div class="kpi-val {inv_status_cls}">{inv_label}</div>
        <div class="kpi-sub">Max p99 decision latency: {max_p99:.1f} us</div>
      </div>
    </section>

    <section class="card">
      <div class="card-head">
        <div>
          <h2>Head-to-Head Tournament &amp; Stress Benchmarks</h2>
          <p class="subhead">Shared price-time priority LOB with maker rebate (-0.5 bps) and taker fee (2.0 bps)</p>
        </div>
        <div class="pills" id="regimeFilters">{"".join(regime_pills)}</div>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Regime</th><th>Agent</th><th>Mean PnL ± 95% CI</th><th>Step Sharpe</th>
              <th>Max DD</th><th>Max |Q|</th><th>5-Step Markout</th>
              <th>p99 Latency</th><th>Invariants</th>
            </tr>
          </thead>
          <tbody id="benchBody">{"".join(rows_html)}</tbody>
        </table>
      </div>
    </section>

    <section class="card">
      <div class="card-head">
        <div>
          <h2>Toxic Regime Microstructure Telemetry</h2>
          <p class="subhead">Sample episode trace showing real-time VPIN spikes and bounded inventory control</p>
        </div>
        <div class="legend">
          <span><i class="swatch" style="background:#d97706"></i>VPIN [0..1] (dashed: 0.58 defensive)</span>
          <span><i class="swatch" style="background:#1d4ed8"></i>Inventory [-40..+40]</span>
        </div>
      </div>
      <div class="chart-box">
        <canvas id="telemetryChart" width="1060" height="270"></canvas>
        <div class="readout" id="chartReadout">Hover over chart to inspect step-level VPIN, inventory, and equity.</div>
      </div>
    </section>
  </div>

  <script>
    const pills = document.querySelectorAll('#regimeFilters .pill');
    const rows = document.querySelectorAll('#benchBody tr');
    pills.forEach(btn => {{
      btn.addEventListener('click', () => {{
        pills.forEach(p => p.classList.remove('active'));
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
    const padL = 46, padR = 46, padT = 18, padB = 26;
    const plotW = W - padL - padR, plotH = H - padT - padB;

    const renderChart = (hoverIdx = null) => {{
      ctx.clearRect(0, 0, W, H);
      if (trace.length < 2) return;

      // Subtle horizontal gridlines
      ctx.strokeStyle = '#e5e7eb';
      ctx.lineWidth = 1;
      ctx.font = '11px -apple-system, sans-serif';
      [0, 0.25, 0.5, 0.75, 1].forEach(frac => {{
        const y = padT + (1 - frac) * plotH;
        ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
        ctx.fillStyle = '#98a2b3';
        ctx.textAlign = 'right';
        ctx.fillText(frac.toFixed(2), padL - 8, y + 4);
        const invLabel = Math.round(-45 + frac * 90);
        ctx.textAlign = 'left';
        ctx.fillText((invLabel > 0 ? '+' : '') + invLabel, W - padR + 8, y + 4);
      }});

      // Defensive VPIN threshold line (0.58)
      const yThresh = padT + (1 - 0.58) * plotH;
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = 'rgba(217, 119, 6, 0.45)';
      ctx.beginPath(); ctx.moveTo(padL, yThresh); ctx.lineTo(W - padR, yThresh); ctx.stroke();
      ctx.restore();

      const drawSeries = (vals, color, minV, maxV) => {{
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        vals.forEach((v, i) => {{
          const x = padL + (i / (vals.length - 1)) * plotW;
          const y = padT + (1 - (v - minV) / Math.max(1e-6, maxV - minV)) * plotH;
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }});
        ctx.stroke();
      }};

      drawSeries(trace.map(r => r.vpin), '#d97706', 0, 1);
      drawSeries(trace.map(r => r.inventory), '#1d4ed8', -45, 45);

      if (hoverIdx !== null && trace[hoverIdx]) {{
        const x = padL + (hoverIdx / (trace.length - 1)) * plotW;
        ctx.strokeStyle = '#94a3b8';
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, H - padB); ctx.stroke();
      }}
    }};

    renderChart();
    canvas.addEventListener('mousemove', (e) => {{
      if (trace.length < 2) return;
      const rect = canvas.getBoundingClientRect();
      const scaleX = W / rect.width;
      const x = (e.clientX - rect.left) * scaleX;
      const frac = Math.max(0, Math.min(1, (x - padL) / plotW));
      const idx = Math.round(frac * (trace.length - 1));
      const pt = trace[idx];
      if (pt) {{
        renderChart(idx);
        readout.textContent = `Step t=${{pt.t}} · VPIN: ${{pt.vpin.toFixed(3)}} · Inventory: ${{pt.inventory > 0 ? '+' : ''}}${{pt.inventory}} · Equity: ${{pt.equity >= 0 ? '+' : ''}}${{pt.equity.toFixed(1)}} ticks`;
      }}
    }});
    canvas.addEventListener('mouseleave', () => {{
      renderChart(null);
      readout.textContent = 'Hover over chart to inspect step-level VPIN, inventory, and equity.';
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
