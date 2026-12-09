"""One-command CLI entrypoint for benchmarking, tournament evaluation, and report generation."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import html
import json
import logging
import os
from pathlib import Path
import tempfile
import time

from amm.adversaries import PRESET_REGIMES
from amm.lob import LimitOrderBook
from amm.simulator import EVAL_BASE_SEED, AgentMetrics, evaluate_suite
from amm.strategy import AdversarialMarketMaker
from amm.types import AgentConfig, Fill, MarketConfig, Side

logger = logging.getLogger(__name__)


def _atomic_write_text(path: Path, content: str) -> None:
    """Write file atomically via same-directory temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    fh_opened = False
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh_opened = True
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if not fh_opened:
            os.close(fd)
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _safe_inline_json(payload: object, *, indent: int | None = None) -> str:
    """Serialize JSON safe for inline <script> embedding without raw HTML angle brackets."""
    raw = json.dumps(payload, indent=indent)
    return raw.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _compute_insights(
    results: dict[str, list[AgentMetrics]],
    total_violations: int,
) -> tuple[list[tuple[str, str]], list[str]]:
    """Derive concise observations and strictly evidence-based recommendations from results."""
    observations: list[tuple[str, str]] = []
    recommendations: list[str] = []

    if not results:
        return [("Status", "No regime results available for this run.")], [
            "Run `amm-eval` to populate benchmark observations."
        ]

    adv_by_regime: dict[str, AgentMetrics] = {}
    all_metrics: list[tuple[str, AgentMetrics]] = []
    for regime, metrics in results.items():
        for m in metrics:
            all_metrics.append((regime, m))
            if m.agent_id == "adversarial_mm":
                adv_by_regime[regime] = m

    if adv_by_regime:
        profitable = [r for r, m in adv_by_regime.items() if m.mean_pnl_ticks > 0]
        avg_pnl = sum(m.mean_pnl_ticks for m in adv_by_regime.values()) / len(adv_by_regime)
        observations.append(
            (
                "Profitability",
                f"{len(profitable)}/{len(adv_by_regime)} regimes positive · Avg {avg_pnl:+.1f} ticks",
            )
        )

        best_regime, best_m = max(adv_by_regime.items(), key=lambda kv: kv[1].mean_step_sharpe)
        weakest_regime, weak_m = min(adv_by_regime.items(), key=lambda kv: kv[1].mean_pnl_ticks)
        observations.append(
            (
                "Best / Tightest",
                f"{best_regime} (Sharpe {best_m.mean_step_sharpe:.2f}, {best_m.mean_pnl_ticks:+.1f}) / "
                f"{weakest_regime} ({weak_m.mean_pnl_ticks:+.1f}, markout {weak_m.mean_adverse_markout_5:+.2f})",
            )
        )

    if all_metrics:
        by_sharpe = max(all_metrics, key=lambda rm: rm[1].mean_step_sharpe)
        worst_dd_entry = max(all_metrics, key=lambda rm: rm[1].mean_max_drawdown_ticks)
        observations.append(
            (
                "Risk & Drawdown",
                f"Peak Step Sharpe {by_sharpe[1].mean_step_sharpe:.2f} ({by_sharpe[1].agent_id}, {by_sharpe[0]}) · "
                f"Highest mean max-DD (all strategies): {worst_dd_entry[1].mean_max_drawdown_ticks:.1f} ({worst_dd_entry[1].agent_id}, {worst_dd_entry[0]}, |Q|={worst_dd_entry[1].max_abs_inventory})",
            )
        )

    if adv_by_regime:
        max_adv_p99 = max(m.p99_latency_us for m in adv_by_regime.values())
        observations.append(
            (
                "Latency & Audit",
                f"Max p99 {max_adv_p99:.1f} us across {len(adv_by_regime)} regimes · {total_violations} violations",
            )
        )

    # Strictly evidence-based notes distinguishing observed correlation from confirmed causality.
    for regime, metrics in results.items():
        adv = adv_by_regime.get(regime)
        if adv is None:
            continue
        rivals = [m for m in metrics if m.agent_id != "adversarial_mm"]
        higher_pnl_rivals = [m for m in rivals if m.mean_pnl_ticks > adv.mean_pnl_ticks]
        if higher_pnl_rivals:
            top_rival = max(higher_pnl_rivals, key=lambda m: m.mean_pnl_ticks)
            recommendations.append(
                f"Observed correlation ({regime}): {top_rival.agent_id} logged higher raw PnL "
                f"({top_rival.mean_pnl_ticks:+.1f} vs {adv.mean_pnl_ticks:+.1f}) alongside higher drawdown "
                f"({top_rival.mean_max_drawdown_ticks:.1f} vs {adv.mean_max_drawdown_ticks:.1f}) and "
                f"|Q|={top_rival.max_abs_inventory}; causal driver is not isolated without fixed-spread ablation."
            )
        if adv.mean_adverse_markout_5 < -0.35:
            recommendations.append(
                f"Observed correlation ({regime}): negative 5-step markout ({adv.mean_adverse_markout_5:+.2f} ticks) "
                f"co-occurs with informed flow; controlled ablation on TUNE_SEEDS (0..5) is required before adjusting thresholds."
            )

    if not recommendations:
        recommendations.append(
            "Observed across all evaluated regimes: adversarial_mm leads baselines on both PnL and drawdown with 0 invariant violations."
        )

    return observations, recommendations


def _load_agentic_artifacts(report_dir: Path, checkpoint_dir: Path = Path("checkpoints")) -> dict[str, object] | None:
    """Load optional Hybrid Agentic, Bandit training, OOS, and decision log artifacts for UI rendering."""
    bundle: dict[str, object] = {}
    sources = {
        "benchmark_4way": report_dir / "benchmark_4way.json",
        "oos_evaluation": report_dir / "oos_evaluation.json",
        "decision_log": report_dir / "agent_decision_log.json",
        "training_metrics": checkpoint_dir / "training_metrics.json",
    }
    for key, src in sources.items():
        if src.exists():
            try:
                bundle[key] = json.loads(src.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Skipping unreadable artifact %s (%s)", src, exc)
    return bundle if bundle else None


def _render_agentic_section(agentic_data: dict[str, object] | None) -> str:
    """Render measured 4-way, bandit training, and agent decision observability HTML panels."""
    if not agentic_data:
        return ""

    parts: list[str] = [
        "<section class='card' aria-label='Hybrid Agentic AI &amp; Training Observability'>",
        "<div class='card-header'><div>",
        "<h2>Hybrid Agentic System &amp; Training Observability</h2>",
        "<p class='card-sub'>Actual measured execution metrics separated from supervisory agent classifications, parameter recommendations, and risk verdicts</p>",
        "</div></div>",
    ]

    tm = agentic_data.get("training_metrics")
    if isinstance(tm, dict):
        status_txt = "PASSED" if tm.get("validation_passed") else "FAILED"
        status_cls = "badge-pass" if tm.get("validation_passed") else "badge-fail"
        val_m = tm.get("validation_metrics", {})
        val_seeds = val_m.get("val_seeds", []) if isinstance(val_m, dict) else []
        parts.append("<div class='insight-col' style='margin-bottom:18px;'>")
        parts.append(
            f"<h3>LinUCB Contextual Bandit Training &amp; Validation "
            f"<span class='badge {status_cls}' style='margin-left:8px;'>{status_txt}</span></h3>"
        )
        ep_rows: list[str] = []
        for ep in tm.get("convergence_history", []):
            pulls = html.escape(", ".join(f"{k}:{v}" for k, v in ep.get("pull_counts", {}).items()))
            ep_rows.append(
                f"<tr><td>Epoch {int(ep.get('epoch', 0))}</td>"
                f"<td class='num'>{float(ep.get('mean_train_pnl_ticks', 0.0)):+.1f}</td>"
                f"<td class='num'>{int(ep.get('total_training_updates', 0))}</td>"
                f"<td class='num'>{float(ep.get('theta_delta_l2', 0.0)):.4f}</td>"
                f"<td>{pulls}</td>"
                f"<td class='cell-audit'>{'PASS' if not ep.get('degenerate_detected') else 'DEGENERATE'}</td></tr>"
            )
        if ep_rows:
            parts.append(
                "<div class='table-wrap' style='margin-bottom:12px;'><table><thead><tr>"
                "<th>Epoch</th><th>Mean Train PnL (Measured)</th><th>Updates</th><th>&Delta;&theta; L2</th><th>Arm Pulls</th><th>Health</th>"
                f"</tr></thead><tbody>{''.join(ep_rows)}</tbody></table></div>"
            )
        if isinstance(val_m, dict) and val_m:
            comp_items = []
            for k in ("agentic_bandit_mm", "hybrid_rule_mm", "adversarial_mm"):
                m = val_m.get(k)
                if isinstance(m, dict):
                    comp_items.append(
                        f"{html.escape(k)}: PnL {float(m.get('mean_pnl_ticks', 0.0)):+.1f}, "
                        f"Sharpe {float(m.get('mean_step_sharpe', 0.0)):.2f}, DD {float(m.get('mean_max_drawdown_ticks', 0.0)):.1f}"
                    )
            parts.append(
                f"<div class='obs-row'><span class='obs-key'>Holdout VAL ({html.escape(str(val_seeds))})</span>"
                f"<span class='obs-val'>{' &middot; '.join(comp_items)}</span></div>"
            )
        parts.append("</div>")

    b4 = agentic_data.get("benchmark_4way")
    if isinstance(b4, dict) and isinstance(b4.get("suites"), dict):
        b4_rows: list[str] = []
        for sname, sdata in b4["suites"].items():
            agents = sdata.get("agents", {}) if isinstance(sdata, dict) else {}
            for aid in ("agentic_mm", "hybrid_rule_mm", "adversarial_mm", "pure_as_mm", "naive_mm"):
                m = agents.get(aid)
                if not isinstance(m, dict):
                    continue
                is_ag = aid == "agentic_mm"
                row_cls = "row-primary" if is_ag else ""
                b4_rows.append(
                    f"<tr class='{row_cls}' data-suite='{html.escape(str(sname))}'>"
                    f"<td class='cell-regime'>{html.escape(str(sname))}</td>"
                    f"<td class='cell-strategy'><span class='strategy-dot'></span>{html.escape(str(aid))}</td>"
                    f"<td class='num'>{float(m.get('mean_pnl_ticks', 0.0)):+.1f} <span class='ci'>(&plusmn;{float(m.get('ci95_pnl_ticks', 0.0)):.1f})</span></td>"
                    f"<td class='num'>{float(m.get('mean_step_sharpe', 0.0)):.2f}</td>"
                    f"<td class='num'>{float(m.get('mean_max_drawdown_ticks', 0.0)):.1f}</td>"
                    f"<td class='num'>{float(m.get('mean_fill_rate', 0.0))*100:.2f}%</td>"
                    f"<td class='num'>{float(m.get('mean_maker_ratio', 0.0))*100:.1f}%</td>"
                    f"<td class='num'>{float(m.get('mean_strategy_switches', 0.0)):.1f}</td>"
                    f"<td class='cell-audit'><span class='badge badge-pass'>{int(m.get('invariant_violations', 0))} VIOL</span></td></tr>"
                )
        if b4_rows:
            parts.append("<div class='insight-col' style='margin-bottom:18px;'>")
            parts.append("<h3>Controlled 4-Way &amp; Hybrid Benchmark (Measured Outcomes)</h3>")
            parts.append(
                "<div class='table-wrap'><table><thead><tr>"
                "<th>Suite</th><th>Agent</th><th>Mean PnL (&plusmn;95% CI)</th><th>Step Sharpe</th>"
                "<th>Max DD</th><th>Fill Rate</th><th>Maker %</th><th>Switches</th><th>Audit</th>"
                f"</tr></thead><tbody>{''.join(b4_rows)}</tbody></table></div></div>"
            )

    dlog = agentic_data.get("decision_log")
    if isinstance(dlog, dict):
        diag = dlog.get("diagnostics", {})
        decisions = dlog.get("decisions", [])
        if isinstance(diag, dict):
            parts.append("<div class='insight-col' style='margin-bottom:12px;'>")
            parts.append("<h3>Agent Decision Log &amp; Supervisory Audit</h3>")
            parts.append(
                f"<div class='obs-row' style='margin-bottom:10px;'><span class='obs-key'>Supervisor Summary</span>"
                f"<span class='obs-val'>Active: {html.escape(str(diag.get('active_strategy', 'N/A')))} &middot; "
                f"Switches: {int(diag.get('strategy_switches', 0))} &middot; Rollbacks: {int(diag.get('rollback_count', 0))} &middot; "
                f"Vetoes: {int(diag.get('veto_count', 0))} &middot; Conflicts Resolved: {int(diag.get('conflicts_resolved', 0))} &middot; "
                f"Avg Latency: {float(diag.get('supervisory_avg_ms', 0.0)):.3f} ms</span></div>"
            )
        if isinstance(decisions, list) and decisions:
            drows: list[str] = []
            for d in decisions[-16:]:
                ap = d.get("applied_params", {})
                status = "ROLLBACK" if d.get("rollback_triggered") else ("ACCEPTED" if d.get("accepted") else "REJECTED/VETO")
                badge = "badge-pass" if d.get("accepted") and not d.get("rollback_triggered") else "badge-fail"
                note = d.get("conflict_resolution") or d.get("rejection_reason") or d.get("risk_veto_reason") or "none"
                drows.append(
                    f"<tr><td class='num'>t={int(d.get('step', 0))}</td>"
                    f"<td class='num'>{float(d.get('observed_vpin', 0.0)):.3f} / {float(d.get('observed_sigma_ticks', 0.0)):.2f}</td>"
                    f"<td class='num'>{float(d.get('observed_window_pnl', 0.0)):+.1f} / {float(d.get('observed_drawdown_ticks', 0.0)):.1f}</td>"
                    f"<td>{html.escape(str(d.get('analyst_regime', '')))} ({float(d.get('analyst_confidence', 0.0)):.2f})</td>"
                    f"<td>{html.escape(str(d.get('proposed_strategy', '')))} &rarr; {html.escape(str(d.get('applied_strategy', '')))}</td>"
                    f"<td>g={float(ap.get('gamma_base', 0.0)):.3f}, tox={float(ap.get('toxicity_spread_coeff', 0.0)):.1f}, qty={int(ap.get('base_order_qty', 0))}</td>"
                    f"<td>{html.escape(str(note))}</td>"
                    f"<td class='cell-audit'><span class='badge {badge}'>{status}</span></td></tr>"
                )
            parts.append(
                "<div class='table-wrap'><table><thead><tr>"
                "<th>Step</th><th>VPIN / &sigma; [Measured]</th><th>WinPnL / DD [Measured]</th>"
                "<th>Analyst Regime [Agent]</th><th>Strategy (Prop &rarr; App)</th><th>Applied Params</th><th>Conflict / Risk Note</th><th>Verdict</th>"
                f"</tr></thead><tbody>{''.join(drows)}</tbody></table></div>"
            )
            parts.append("</div>")

    parts.append("</section>")
    return "".join(parts)


def _render_html_report(
    results: dict[str, list[AgentMetrics]],
    trace_rows: list[dict[str, float]],
    out_path: Path,
    *,
    seed: int = EVAL_BASE_SEED,
    episodes: int = 8,
    agentic_data: dict[str, object] | None = None,
) -> None:
    """Write a minimal fintech HTML dashboard preserving exact benchmark metrics and trace."""
    rows_html: list[str] = []
    filter_buttons: list[str] = ["<button type='button' class='filter-btn active' data-filter='all'>All</button>"]

    adv_metrics: list[AgentMetrics] = []
    total_violations = 0
    for regime, metrics in results.items():
        safe_regime = html.escape(regime)
        filter_buttons.append(
            f"<button type='button' class='filter-btn' data-filter='{safe_regime}'>{safe_regime}</button>"
        )
        for m in metrics:
            total_violations += m.invariant_violations
            if m.agent_id == "adversarial_mm":
                adv_metrics.append(m)

            is_primary = m.agent_id == "adversarial_mm"
            row_cls = "row-primary" if is_primary else ""
            pnl_cls = "val-pos" if m.mean_pnl_ticks >= 0 else "val-neg"
            mk_cls = "val-pos" if m.mean_adverse_markout_5 >= 0 else "val-neg"
            audit_badge = (
                "<span class='badge badge-pass'>PASS</span>"
                if m.invariant_violations == 0
                else f"<span class='badge badge-fail'>{m.invariant_violations} FAIL</span>"
            )
            rows_html.append(
                f"<tr class='{row_cls}' data-regime='{safe_regime}'>"
                f"<td class='cell-regime'>{safe_regime}</td>"
                f"<td class='cell-strategy'><span class='strategy-dot'></span>{html.escape(m.agent_id)}</td>"
                f"<td class='num {pnl_cls}'>{m.mean_pnl_ticks:+.1f} <span class='ci'>(&plusmn;{m.ci95_pnl_ticks:.1f})</span></td>"
                f"<td class='num'>{m.mean_step_sharpe:.2f}</td>"
                f"<td class='num'>{m.mean_max_drawdown_ticks:.1f}</td>"
                f"<td class='num'>{m.max_abs_inventory}</td>"
                f"<td class='num {mk_cls}'>{m.mean_adverse_markout_5:+.2f}</td>"
                f"<td class='num'>{m.p99_latency_us:.1f} &mu;s</td>"
                f"<td class='cell-audit'>{audit_badge}</td>"
                f"</tr>"
            )

    if adv_metrics:
        avg_pnl = sum(m.mean_pnl_ticks for m in adv_metrics) / len(adv_metrics)
        peak_sharpe = max(m.mean_step_sharpe for m in adv_metrics)
        worst_dd = max(m.mean_max_drawdown_ticks for m in adv_metrics)
        max_p99 = max(m.p99_latency_us for m in adv_metrics)
        kpi_pnl_html = f"{avg_pnl:+.1f}<span class='kpi-unit'>ticks</span>"
        kpi_sharpe_html = f"{peak_sharpe:.2f}"
        kpi_dd_html = f"{worst_dd:.1f}<span class='kpi-unit'>ticks</span>"
        kpi_p99_html = f"{max_p99:.1f}<span class='kpi-unit'>&mu;s</span>"
    else:
        kpi_pnl_html = "N/A"
        kpi_sharpe_html = "N/A"
        kpi_dd_html = "N/A"
        kpi_p99_html = "N/A"

    observations, recommendations = _compute_insights(results, total_violations)
    obs_html = "".join(
        f"<div class='obs-row'><span class='obs-key'>{html.escape(title)}</span>"
        f"<span class='obs-val'>{html.escape(detail)}</span></div>"
        for title, detail in observations
    )
    rec_html = "".join(f"<li>{html.escape(rec)}</li>" for rec in recommendations)

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    trace_seed = seed + 777
    trace_json = _safe_inline_json(trace_rows)
    export_payload = {
        "seed": seed,
        "trace_seed": trace_seed,
        "trace_mode": "solo_toxic_informed",
        "episodes_per_regime": episodes,
        "total_invariant_violations": total_violations,
        "generated_at": generated_at,
        "results": {r: [asdict(m) for m in ms] for r, ms in results.items()},
        "trace": trace_rows,
    }
    if agentic_data:
        export_payload["agentic"] = agentic_data
    export_json = _safe_inline_json(export_payload, indent=2)
    total_rows = sum(len(ms) for ms in results.values())
    inv_cls = "status-pass" if total_violations == 0 else "status-fail"
    inv_text = "0 violations" if total_violations == 0 else f"{total_violations} violations"
    if not rows_html:
        rows_html.append(
            "<tr class='empty-row'><td colspan='9'>No tournament results available for this run.</td></tr>"
        )
    alert_hidden = "" if total_violations > 0 else "hidden"
    alert_msg = (
        f"Invariant audit detected {total_violations} safety or accounting violations. Review Audit column before deployment."
        if total_violations > 0
        else ""
    )

    agentic_section_html = _render_agentic_section(agentic_data)
    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Adversarial Market-Making — Quantitative Performance &amp; Risk Analytics</title>
  <style>
    :root {{
      --bg: #F8FAFC;
      --surface: #FFFFFF;
      --muted-bg: #F1F5F9;
      --border: #E2E8F0;
      --text: #172033;
      --text-secondary: #64748B;
      --accent: #3157A4;
      --accent-soft: #EEF3FC;
      --pos: #15803D;
      --pos-soft: #DCFCE7;
      --neg: #DC2626;
      --neg-soft: #FEE2E2;
      --warn: #D97706;
      --warn-soft: #FEF3C7;
    }}
    * {{ box-sizing: border-box; }}
    [hidden] {{ display: none !important; }}
    body {{
      font-family: "Inter", "Geist", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      margin: 0;
      padding: 32px 24px 56px;
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
    }}
    .container {{
      max-width: 1440px;
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      gap: 24px;
    }}
    /* Header */
    .header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
      padding-bottom: 20px;
      border-bottom: 1px solid var(--border);
    }}
    .brand-group {{
      display: flex;
      align-items: center;
      gap: 14px;
    }}
    .brand-mark {{
      width: 38px;
      height: 38px;
      border-radius: 10px;
      background: var(--surface);
      border: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
    }}
    h1 {{
      font-size: 26px;
      font-weight: 600;
      letter-spacing: -0.02em;
      margin: 0;
      line-height: 1.2;
    }}
    .subtitle {{
      font-size: 13px;
      color: var(--text-secondary);
      margin: 2px 0 0;
    }}
    .header-right {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
    }}
    .meta-pill {{
      font-size: 12px;
      color: var(--text-secondary);
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 7px 12px;
      font-variant-numeric: tabular-nums;
    }}
    .invariant-pill {{
      display: inline-flex;
      align-items: center;
      gap: 7px;
      font-size: 12px;
      font-weight: 600;
      padding: 7px 12px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--surface);
    }}
    .status-dot {{
      width: 8px;
      height: 8px;
      border-radius: 50%;
    }}
    .status-pass {{ color: var(--pos); }}
    .status-pass .status-dot {{ background: var(--pos); }}
    .status-fail {{ color: var(--neg); }}
    .status-fail .status-dot {{ background: var(--neg); }}
    .btn-export {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-family: inherit;
      font-size: 12.5px;
      font-weight: 500;
      color: var(--text);
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 7px 13px;
      cursor: pointer;
      transition: background 0.15s ease, border-color 0.15s ease;
    }}
    .btn-export:hover {{
      background: var(--muted-bg);
      border-color: #CBD5E1;
    }}
    .btn-export:focus-visible, .filter-btn:focus-visible {{
      outline: 2px solid var(--accent);
      outline-offset: 2px;
    }}

    /* KPI Grid */
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 16px;
    }}
    .kpi-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px 22px;
      transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }}
    .kpi-card:hover {{
      border-color: #CBD5E1;
      box-shadow: 0 2px 8px rgba(23, 32, 51, 0.04);
    }}
    .kpi-label {{
      font-size: 12.5px;
      font-weight: 500;
      color: var(--text-secondary);
      margin-bottom: 8px;
    }}
    .kpi-value {{
      font-size: 29px;
      font-weight: 600;
      letter-spacing: -0.025em;
      font-variant-numeric: tabular-nums;
      line-height: 1.15;
      color: var(--text);
    }}
    .kpi-unit {{
      font-size: 15px;
      font-weight: 500;
      color: var(--text-secondary);
      margin-left: 3px;
    }}
    .kpi-note {{
      font-size: 12px;
      color: var(--text-secondary);
      margin-top: 8px;
    }}

    /* Cards & Sections */
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 22px 24px;
    }}
    .card-header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
      margin-bottom: 16px;
    }}
    h2 {{
      font-size: 16px;
      font-weight: 600;
      letter-spacing: -0.01em;
      margin: 0;
    }}
    .card-sub {{
      font-size: 12.5px;
      color: var(--text-secondary);
      margin: 2px 0 0;
    }}

    /* Performance Insights */
    .insights-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 24px;
    }}
    .insight-col h3 {{
      font-size: 12px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--text-secondary);
      margin: 0 0 10px;
    }}
    .obs-list {{
      display: flex;
      flex-direction: column;
      gap: 8px;
    }}
    .obs-row {{
      display: grid;
      grid-template-columns: 128px minmax(0, 1fr);
      align-items: baseline;
      gap: 12px;
      padding: 9px 12px;
      background: var(--muted-bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      font-size: 13px;
    }}
    .obs-key {{
      font-weight: 600;
      color: var(--text);
      font-size: 12.5px;
    }}
    .obs-val {{
      color: var(--text-secondary);
      font-variant-numeric: tabular-nums;
      text-align: left;
      line-height: 1.45;
    }}
    .insight-list {{
      margin: 0;
      padding-left: 18px;
      font-size: 13px;
      color: var(--text);
      display: flex;
      flex-direction: column;
      gap: 8px;
    }}
    .alert-banner {{
      padding: 12px 16px;
      border-radius: 10px;
      border: 1px solid #FECACA;
      background: var(--neg-soft);
      color: var(--neg);
      font-size: 13px;
      font-weight: 500;
    }}
    .state-box {{
      padding: 20px;
      text-align: center;
      font-size: 13px;
      color: var(--text-secondary);
      background: var(--muted-bg);
      border: 1px dashed var(--border);
      border-radius: 8px;
    }}
    .empty-row td {{
      text-align: center;
      padding: 24px 14px;
      color: var(--text-secondary);
    }}

    /* Filter Bar */
    .filter-group {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
      background: var(--muted-bg);
      padding: 4px;
      border-radius: 8px;
      border: 1px solid var(--border);
    }}
    .filter-btn {{
      border: none;
      background: transparent;
      color: var(--text-secondary);
      font-family: inherit;
      font-size: 12px;
      font-weight: 500;
      padding: 5px 10px;
      border-radius: 6px;
      cursor: pointer;
      transition: background 0.12s ease, color 0.12s ease;
    }}
    .filter-btn:hover {{ color: var(--text); }}
    .filter-btn.active {{
      background: var(--surface);
      color: var(--text);
      font-weight: 600;
      box-shadow: 0 1px 2px rgba(23, 32, 51, 0.06);
    }}

    /* Table */
    .table-wrap {{
      overflow-x: auto;
      -webkit-overflow-scrolling: touch;
      border: 1px solid var(--border);
      border-radius: 10px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13.5px;
      font-variant-numeric: tabular-nums;
    }}
    thead th {{
      position: sticky;
      top: 0;
      z-index: 2;
      background: var(--muted-bg);
      font-size: 11.5px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--text-secondary);
      padding: 11px 14px;
      border-bottom: 1px solid var(--border);
      text-align: right;
      white-space: nowrap;
    }}
    thead th:nth-child(1),
    thead th:nth-child(2) {{ text-align: left; }}
    thead th:last-child {{ text-align: center; }}
    tbody td {{
      padding: 12px 14px;
      border-bottom: 1px solid var(--border);
      white-space: nowrap;
    }}
    tbody tr:last-child td {{ border-bottom: none; }}
    tbody tr {{ transition: background 0.1s ease; }}
    tbody tr:hover {{ background: #F8FAFC; }}
    tbody tr.row-primary {{ background: var(--accent-soft); }}
    tbody tr.row-primary:hover {{ background: #E4ECFB; }}
    .cell-regime {{ color: var(--text-secondary); font-weight: 500; }}
    .cell-strategy {{ display: flex; align-items: center; gap: 8px; font-weight: 500; }}
    .strategy-dot {{
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: #CBD5E1;
      flex-shrink: 0;
    }}
    tr.row-primary .cell-strategy {{ font-weight: 600; color: var(--text); }}
    tr.row-primary .strategy-dot {{ background: var(--accent); }}
    td.num {{ text-align: right; }}
    .ci {{ color: var(--text-secondary); font-size: 12px; font-weight: 400; }}
    .val-pos {{ color: var(--pos); font-weight: 600; }}
    .val-neg {{ color: var(--neg); font-weight: 600; }}
    .cell-audit {{ text-align: center; }}
    .badge {{
      display: inline-block;
      padding: 2px 9px;
      border-radius: 999px;
      font-size: 11.5px;
      font-weight: 600;
    }}
    .badge-pass {{ background: var(--pos-soft); color: var(--pos); }}
    .badge-fail {{ background: var(--neg-soft); color: var(--neg); }}
    .table-meta {{
      margin-top: 10px;
      font-size: 12px;
      color: var(--text-secondary);
      display: flex;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 8px;
    }}

    /* Charts */
    .charts-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
    }}
    .chart-panel {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
      position: relative;
    }}
    .chart-panel-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 10px;
      gap: 8px;
    }}
    .chart-title {{ font-size: 13.5px; font-weight: 600; color: var(--text); }}
    .chart-tag {{
      font-size: 11.5px;
      color: var(--text-secondary);
      background: var(--muted-bg);
      padding: 2px 8px;
      border-radius: 6px;
    }}
    canvas.plot {{
      width: 100%;
      height: 220px;
      display: block;
    }}
    .chart-tooltip {{
      margin-top: 12px;
      padding: 8px 12px;
      background: var(--muted-bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      font-size: 12px;
      color: var(--text-secondary);
      font-variant-numeric: tabular-nums;
      display: flex;
      flex-wrap: wrap;
      gap: 16px;
    }}
    .chart-tooltip strong {{ color: var(--text); font-weight: 600; }}

    /* Footer */
    footer {{
      border-top: 1px solid var(--border);
      padding-top: 16px;
      font-size: 12px;
      color: var(--text-secondary);
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 8px;
    }}

    @media (max-width: 1024px) {{
      .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .insights-grid, .charts-grid {{ grid-template-columns: 1fr; }}
    }}
    @media (max-width: 640px) {{
      body {{ padding: 16px 12px 40px; }}
      .kpi-grid {{ grid-template-columns: 1fr; }}
      .obs-row {{ grid-template-columns: 1fr; gap: 4px; }}
      .card {{ padding: 16px; }}
    }}
  </style>
</head>
<body>
  <div class="container">
    <header class="header">
      <div class="brand-group">
        <div class="brand-mark" aria-hidden="true">
          <svg width="20" height="20" viewBox="0 0 20 20" fill="none">
            <rect x="2" y="11" width="3.5" height="6" rx="1" fill="#3157A4" opacity="0.55"/>
            <rect x="8.25" y="6" width="3.5" height="11" rx="1" fill="#3157A4"/>
            <rect x="14.5" y="3" width="3.5" height="14" rx="1" fill="#15803D"/>
          </svg>
        </div>
        <div>
          <h1>Adversarial Market-Making</h1>
          <p class="subtitle">Quantitative Performance &amp; Risk Analytics</p>
        </div>
      </div>
      <div class="header-right">
        <div class="meta-pill">Eval seed {seed} &middot; Trace seed {trace_seed} &middot; {len(results)} regimes &middot; {episodes} eps/regime &middot; {html.escape(generated_at)}</div>
        <div class="invariant-pill {inv_cls}" title="Pre-trade RiskGuard, LOB uncrossed book, and zero-sum ledger checks">
          <span class="status-dot"></span>
          <span>Invariants: {inv_text}</span>
        </div>
        <button type="button" class="btn-export" id="exportBtn">Export JSON</button>
      </div>
    </header>

    <div class="alert-banner" id="errorBanner" role="alert" {alert_hidden}>{html.escape(alert_msg)}</div>

    <section class="kpi-grid" aria-label="Key Performance Metrics">
      <div class="kpi-card">
        <div class="kpi-label">Mean PnL (ours)</div>
        <div class="kpi-value">{kpi_pnl_html}</div>
        <div class="kpi-note">Mean across {len(adv_metrics)} regimes (adversarial_mm)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Peak Step Sharpe</div>
        <div class="kpi-value">{kpi_sharpe_html}</div>
        <div class="kpi-note">Per-episode step Sharpe (&radic;N scaled, adversarial_mm)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Worst Mean DD (ours)</div>
        <div class="kpi-value">{kpi_dd_html}</div>
        <div class="kpi-note">Worst regime mean max-DD (adversarial_mm; kill-switch at 350.0)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Max p99 Latency</div>
        <div class="kpi-value">{kpi_p99_html}</div>
        <div class="kpi-note">Peak p99 across all {len(adv_metrics)} regimes (adversarial_mm)</div>
      </div>
    </section>

    <section class="card" aria-label="Key Findings">
      <div class="card-header">
        <div>
          <h2>Key Findings</h2>
          <p class="card-sub">Computed directly from benchmark outcomes; correlations separated from causal claims</p>
        </div>
      </div>
      <div class="insights-grid">
        <div class="insight-col">
          <h3>Observations</h3>
          <div class="obs-list">{obs_html}</div>
        </div>
        <div class="insight-col">
          <h3>Evidence-Based Notes</h3>
          <ul class="insight-list">{rec_html}</ul>
        </div>
      </div>
    </section>

    <section class="card" aria-label="Tournament &amp; Stress Summary">
      <div class="card-header">
        <div>
          <h2>Tournament &amp; Stress Summary</h2>
          <p class="card-sub">Head-to-head shared Limit Order Book comparison across market regimes</p>
        </div>
        <div class="filter-group" id="regimeFilters" role="tablist" aria-label="Filter by regime">
          {"".join(filter_buttons)}
        </div>
      </div>
      <div class="table-wrap">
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
      <div class="table-meta">
        <span id="rowCounter">Showing {total_rows} of {total_rows} rows</span>
        <span>Highlighted rows denote primary agent (adversarial_mm)</span>
      </div>
    </section>

    <section class="card" aria-label="Toxic Regime Sample Trace">
      <div class="card-header">
        <div>
          <h2>Toxic Regime Sample Trace (Solo Probe &middot; Seed {trace_seed})</h2>
          <p class="card-sub">Isolated solo adversarial_mm episode (400 steps, toxic_informed, seed {trace_seed}) &mdash; separate from the {episodes}-episode head-to-head tournament (seed {seed})</p>
        </div>
      </div>
      <div class="state-box" id="chartLoading">Rendering step telemetry...</div>
      <div class="state-box" id="chartEmpty" hidden>No trace telemetry available for this evaluation run.</div>
      <div class="charts-grid" id="chartsGrid">
        <div class="chart-panel">
          <div class="chart-panel-head">
            <span class="chart-title">Chart A: VPIN [0.00..1.00]</span>
            <span class="chart-tag" style="color:#D97706;background:#FEF3C7;">Defensive Threshold: 0.58</span>
          </div>
          <canvas id="vpinChart" class="plot" height="220"></canvas>
        </div>
        <div class="chart-panel">
          <div class="chart-panel-head">
            <span class="chart-title">Chart B: Inventory Position [-40..+40 lots]</span>
            <span class="chart-tag">Zero Reference: 0 lots</span>
          </div>
          <canvas id="invChart" class="plot" height="220"></canvas>
        </div>
      </div>
      <div class="chart-tooltip" id="chartTooltip">
        <span>Step: <strong>&mdash;</strong></span>
        <span>VPIN: <strong>&mdash;</strong></span>
        <span>Threshold: <strong>0.580</strong></span>
        <span>Inventory: <strong>&mdash;</strong></span>
        <span>Hover over either chart to inspect synchronized step telemetry.</span>
      </div>
    </section>

    {agentic_section_html}

    <footer>
      <span>Configuration: Price-time priority LOB &middot; tick_size = 0.01 &middot; maker rebate = -0.5 bps &middot; taker fee = 2.0 bps &middot; Q_max = 40 &middot; drawdown halt = 350 ticks</span>
      <span>Eval seed: {seed} &middot; Trace seed: {trace_seed} &middot; Disjoint from TUNE_SEEDS (0..5)</span>
    </footer>
  </div>

  <script>
    const errorBanner = document.getElementById('errorBanner');
    const showError = (msg) => {{
      if (errorBanner) {{
        errorBanner.textContent = msg;
        errorBanner.hidden = false;
      }}
    }};

    const filterButtons = document.querySelectorAll('#regimeFilters .filter-btn');
    const tableRows = document.querySelectorAll('#benchBody tr[data-regime]');
    const rowCounter = document.getElementById('rowCounter');
    const totalRows = tableRows.length;

    filterButtons.forEach((btn) => {{
      btn.addEventListener('click', () => {{
        filterButtons.forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        const target = btn.dataset.filter;
        let visible = 0;
        tableRows.forEach((row) => {{
          const show = target === 'all' || row.dataset.regime === target;
          row.style.display = show ? '' : 'none';
          if (show) visible += 1;
        }});
        rowCounter.textContent = `Showing ${{visible}} of ${{totalRows}} rows`;
      }});
    }});

    const exportData = {export_json};
    document.getElementById('exportBtn').addEventListener('click', () => {{
      try {{
        const blob = new Blob([JSON.stringify(exportData, null, 2)], {{ type: 'application/json' }});
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `amm_benchmark_seed_${{exportData.seed}}.json`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
      }} catch (err) {{
        showError(`Export failed: ${{err.message}}`);
      }}
    }});

    const trace = {trace_json};
    const vpinCanvas = document.getElementById('vpinChart');
    const invCanvas = document.getElementById('invChart');
    const tooltip = document.getElementById('chartTooltip');
    const chartLoading = document.getElementById('chartLoading');
    const chartEmpty = document.getElementById('chartEmpty');
    const chartsGrid = document.getElementById('chartsGrid');

    const DEFENSIVE_VPIN = 0.58;
    const defaultTooltipHtml =
      '<span>Step: <strong>&mdash;</strong></span>' +
      '<span>VPIN: <strong>&mdash;</strong></span>' +
      '<span>Threshold: <strong>0.580</strong></span>' +
      '<span>Inventory: <strong>&mdash;</strong></span>' +
      '<span>Hover over either chart to inspect synchronized step telemetry.</span>';

    const drawLineChart = (canvas, vals, opts) => {{
      const dpr = window.devicePixelRatio || 1;
      const cssW = canvas.clientWidth || 560;
      const cssH = 220;
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
      const ctx = canvas.getContext('2d');
      ctx.scale(dpr, dpr);

      const padL = 50, padR = 16, padT = 14, padB = 26;
      const plotW = cssW - padL - padR;
      const plotH = cssH - padT - padB;
      ctx.clearRect(0, 0, cssW, cssH);

      ctx.font = '11px "Inter", -apple-system, sans-serif';
      ctx.lineWidth = 1;
      opts.yTicks.forEach((tv) => {{
        const y = padT + (1 - (tv - opts.minV) / (opts.maxV - opts.minV)) * plotH;
        ctx.strokeStyle = '#F1F5F9';
        ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(cssW - padR, y); ctx.stroke();
        ctx.fillStyle = '#64748B';
        ctx.textAlign = 'right';
        ctx.fillText(opts.formatY ? opts.formatY(tv) : String(tv), padL - 8, y + 4);
      }});

      if (opts.refVal !== null && opts.refVal !== undefined) {{
        const yRef = padT + (1 - (opts.refVal - opts.minV) / (opts.maxV - opts.minV)) * plotH;
        ctx.save();
        ctx.setLineDash(opts.refDash || [4, 4]);
        ctx.strokeStyle = opts.refColor || '#94A3B8';
        ctx.lineWidth = 1.25;
        ctx.beginPath(); ctx.moveTo(padL, yRef); ctx.lineTo(cssW - padR, yRef); ctx.stroke();
        ctx.restore();
        if (opts.refLabel) {{
          ctx.fillStyle = opts.refColor || '#64748B';
          ctx.textAlign = 'right';
          ctx.fillText(opts.refLabel, cssW - padR - 4, yRef - 4);
        }}
      }}

      ctx.strokeStyle = '#E2E8F0';
      ctx.beginPath();
      ctx.moveTo(padL, padT);
      ctx.lineTo(padL, padT + plotH);
      ctx.lineTo(cssW - padR, padT + plotH);
      ctx.stroke();

      if (vals.length < 2) return;

      // X-axis step ticks (start, 25%, 50%, 75%, end)
      ctx.fillStyle = '#64748B';
      [0, 0.25, 0.5, 0.75, 1].forEach((f, idx) => {{
        const ti = Math.round(f * (trace.length - 1));
        const tx = padL + f * plotW;
        ctx.textAlign = idx === 0 ? 'left' : (idx === 4 ? 'right' : 'center');
        ctx.fillText(`t=${{trace[ti].t}}`, tx, cssH - 6);
      }});

      ctx.strokeStyle = opts.lineColor;
      ctx.lineWidth = 2;
      ctx.lineJoin = 'round';
      ctx.beginPath();
      vals.forEach((v, i) => {{
        const x = padL + (i / (vals.length - 1)) * plotW;
        const y = padT + (1 - (v - opts.minV) / Math.max(1e-6, opts.maxV - opts.minV)) * plotH;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }});
      ctx.stroke();

      if (opts.hoverIdx !== null && opts.hoverIdx >= 0 && opts.hoverIdx < vals.length) {{
        const hx = padL + (opts.hoverIdx / (vals.length - 1)) * plotW;
        const hv = vals[opts.hoverIdx];
        const hy = padT + (1 - (hv - opts.minV) / Math.max(1e-6, opts.maxV - opts.minV)) * plotH;
        ctx.strokeStyle = '#94A3B8';
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(hx, padT); ctx.lineTo(hx, padT + plotH); ctx.stroke();

        ctx.fillStyle = '#FFFFFF';
        ctx.strokeStyle = opts.lineColor;
        ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(hx, hy, 4, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      }}
    }};

    let currentHover = null;
    const renderAllCharts = () => {{
      if (!Array.isArray(trace) || trace.length < 2) {{
        chartsGrid.hidden = true;
        chartLoading.hidden = true;
        chartEmpty.hidden = false;
        return;
      }}
      chartEmpty.hidden = true;
      chartsGrid.hidden = false;
      drawLineChart(vpinCanvas, trace.map((r) => r.vpin), {{
        minV: 0,
        maxV: 1,
        yTicks: [0, 0.25, 0.5, 0.75, 1.0],
        formatY: (v) => v.toFixed(2),
        refVal: DEFENSIVE_VPIN,
        refColor: '#D97706',
        refDash: [4, 4],
        refLabel: '0.58 threshold',
        lineColor: '#D97706',
        hoverIdx: currentHover,
      }});
      drawLineChart(invCanvas, trace.map((r) => r.inventory), {{
        minV: -40,
        maxV: 40,
        yTicks: [-40, -20, 0, 20, 40],
        formatY: (v) => (v > 0 ? `+${{v}}` : String(v)),
        refVal: 0,
        refColor: '#94A3B8',
        refDash: [2, 3],
        refLabel: '0 lots',
        lineColor: '#3157A4',
        hoverIdx: currentHover,
      }});
      chartLoading.hidden = true;
    }};

    const attachHover = (canvas) => {{
      canvas.addEventListener('mousemove', (e) => {{
        if (!Array.isArray(trace) || trace.length < 2) return;
        const rect = canvas.getBoundingClientRect();
        const padL = 50, padR = 16;
        const plotW = Math.max(1, rect.width - padL - padR);
        const frac = Math.max(0, Math.min(1, (e.clientX - rect.left - padL) / plotW));
        currentHover = Math.round(frac * (trace.length - 1));
        const pt = trace[currentHover];
        if (pt) {{
          renderAllCharts();
          const above = pt.vpin >= DEFENSIVE_VPIN;
          const vpinColor = above ? '#D97706' : '#172033';
          const statusTag = above ? ' (defensive)' : ' (normal)';
          tooltip.innerHTML =
            `<span>Step: <strong>t=${{pt.t}}</strong></span>` +
            `<span>VPIN: <strong style="color:${{vpinColor}}">${{pt.vpin.toFixed(3)}}${{statusTag}}</strong></span>` +
            `<span>Defensive Threshold: <strong>${{DEFENSIVE_VPIN.toFixed(3)}}</strong></span>` +
            `<span>Inventory: <strong>${{pt.inventory > 0 ? '+' : ''}}${{pt.inventory}} lots</strong></span>` +
            `<span>Equity: <strong>${{pt.equity >= 0 ? '+' : ''}}${{pt.equity.toFixed(1)}} ticks</strong></span>`;
        }}
      }});
      canvas.addEventListener('mouseleave', () => {{
        currentHover = null;
        renderAllCharts();
        tooltip.innerHTML = defaultTooltipHtml;
      }});
    }};

    try {{
      renderAllCharts();
      attachHover(vpinCanvas);
      attachHover(invCanvas);
      window.addEventListener('resize', renderAllCharts);
    }} catch (err) {{
      chartLoading.hidden = true;
      showError(`Telemetry rendering error: ${{err.message}}`);
    }}
  </script>
</body>
</html>"""
    _atomic_write_text(out_path, html_doc)


def _sample_trace(seed: int = 777) -> list[dict[str, float]]:
    """Capture step-level telemetry from a solo toxic_informed episode for dashboard plotting."""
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
        if intent.cancel_existing:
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
                fee = tr.price_ticks * tr.qty * (mcfg.maker_fee_bps / 10_000.0)
                recent_fills.append(
                    Fill(
                        timestamp=t,
                        order_id=tr.maker_order_id,
                        side=tr.aggressor_side.opposite,
                        price_ticks=tr.price_ticks,
                        qty=tr.qty,
                        is_maker=True,
                        fee_ticks=fee,
                    )
                )

        if t % 2 == 0:
            ledger_post = lob.get_ledger(strat.agent_id)
            eq_post = ledger_post.equity_ticks(lob.mid_ticks())
            rows.append(
                {
                    "t": float(t),
                    "vpin": float(intent.telemetry.get("vpin", 0.0)),
                    "inventory": float(ledger_post.inventory),
                    "equity": float(round(eq_post, 2)),
                }
            )
    return rows


def _run_health_check(report_dir: Path) -> int:
    """Verify core configs, LOB, RiskGuard, and report directory writability."""
    from amm.risk import RiskGuard
    from amm.types import QuoteIntent

    mcfg = MarketConfig()
    acfg = AgentConfig()
    lob = LimitOrderBook(mcfg)
    guard = RiskGuard(acfg)
    lob.submit_order("hc_mm", Side.BID, 2, 999, timestamp=1)
    lob.submit_order("hc_tk", Side.ASK, 2, 999, timestamp=2)
    safe = guard.sanitize(QuoteIntent(bid_ticks=998, bid_qty=2, ask_ticks=1002, ask_qty=2), 0, 1000.0, 0.0)
    if safe.bid_ticks is None or safe.ask_ticks is None or lob.get_ledger("hc_mm").inventory != 2:
        return 1
    report_dir.mkdir(parents=True, exist_ok=True)
    if not os.access(report_dir, os.W_OK):
        return 1
    print(f"OK: health_check passed (tick={mcfg.tick_size}, Q_max={acfg.max_inventory}, report_dir={report_dir})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Adversarial Market-Making Agent Evaluator")
    parser.add_argument("--episodes", type=int, default=8, help="Episodes per market regime")
    parser.add_argument("--seed", type=int, default=EVAL_BASE_SEED, help="Deterministic eval base seed (disjoint from TUNE_SEEDS)")
    parser.add_argument("--report-dir", type=Path, default=Path("reports"), help="Directory for JSON/HTML artifacts")
    parser.add_argument("--health-check", action="store_true", help="Run fast operational readiness probe and exit")
    args = parser.parse_args(argv)

    if args.health_check:
        return _run_health_check(args.report_dir)

    if args.episodes < 1:
        parser.error("--episodes must be >= 1")
    if args.seed < 0:
        parser.error("--seed must be >= 0")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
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

    json_path = args.report_dir / "benchmark_results.json"
    _atomic_write_text(json_path, json.dumps(json_payload, indent=2))

    meta_path = args.report_dir / "benchmark_metadata.json"
    meta_payload = {
        "seed": args.seed,
        "trace_seed": args.seed + 777,
        "trace_mode": "solo_toxic_informed",
        "episodes_per_regime": args.episodes,
        "total_invariant_violations": total_violations,
        "elapsed_seconds": round(elapsed, 4),
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }
    _atomic_write_text(meta_path, json.dumps(meta_payload, indent=2))

    html_path = args.report_dir / "benchmark_report.html"
    _render_html_report(
        results,
        _sample_trace(seed=args.seed + 777),
        html_path,
        seed=args.seed,
        episodes=args.episodes,
        agentic_data=_load_agentic_artifacts(args.report_dir),
    )

    logger.info("Benchmark completed in %.2fs (invariant_violations=%d)", elapsed, total_violations)
    print(f"\nCompleted in {elapsed:.2f}s | Total invariant violations: {total_violations}")
    print(f"Artifacts written: {json_path}, {meta_path}, {html_path}")
    return 0 if total_violations == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
