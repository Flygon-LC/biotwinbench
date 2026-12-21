"""Generate both the GitHub Pages interactive dashboard (`docs/index.html`) and a T3 inline leaderboard chart HTML."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def build_github_pages_html(registry: dict[str, Any], leaderboard: dict[str, Any]) -> str:
    """Build a self-contained, zero-dependency GitHub Pages dashboard for BioTwinBench."""
    reg_json = json.dumps(registry)
    lb_json = json.dumps(leaderboard)
    live_suites = len(leaderboard.get("suites", []))
    total_tasks = int(leaderboard.get("total_tasks", 0))
    total_subs = len(registry.get("sub_benchmarks", []))
    eval_models = sum(1 for e in leaderboard.get("entries", []) if e.get("provider") != "non-ai-reference")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>BioTwinBench — Multi-Scale Whole-Human Computational Biology & Aging Benchmark</title>
<style>
  :root {{
    --bg: #0b0f17;
    --surface: #121826;
    --surface-2: #192234;
    --border: #26324a;
    --text: #e6edf7;
    --muted: #93a4bf;
    --accent: #38bdf8;
    --green: #34d399;
    --amber: #fbbf24;
    --red: #f87171;
    --purple: #a78bfa;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: radial-gradient(circle at top right, #13213c 0%, var(--bg) 52%);
    color: var(--text);
    font-family: var(--sans);
    line-height: 1.55;
  }}
  .wrap {{ max-width: 1140px; margin: 0 auto; padding: 40px 24px 80px; }}
  .badge-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }}
  .badge {{
    font-family: var(--mono); font-size: 12px; padding: 4px 10px;
    border-radius: 999px; border: 1px solid var(--border); background: var(--surface);
    color: var(--muted);
  }}
  .badge.live {{ border-color: rgba(52,211,153,.4); color: var(--green); background: rgba(52,211,153,.08); }}
  h1 {{ font-size: clamp(2rem, 4vw, 3rem); margin: 0 0 12px; letter-spacing: -0.03em; }}
  .subtitle {{ color: var(--muted); font-size: 1.08rem; max-width: 780px; margin: 0 0 28px; }}
  .cta-row {{ display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 36px; }}
  .btn {{
    display: inline-block; text-decoration: none; font-weight: 600; font-size: 14px;
    padding: 10px 18px; border-radius: 10px; border: 1px solid var(--border);
    color: var(--text); background: var(--surface);
  }}
  .btn.primary {{ background: var(--accent); color: #06131f; border-color: var(--accent); }}
  .stats {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 14px; margin-bottom: 40px;
  }}
  .stat {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 18px 20px;
  }}
  .stat .num {{ font-size: 2rem; font-weight: 700; font-family: var(--mono); color: var(--accent); }}
  .stat .lbl {{ font-size: 13px; color: var(--muted); margin-top: 4px; }}
  section {{ margin-top: 44px; }}
  h2 {{ font-size: 1.45rem; margin: 0 0 10px; letter-spacing: -0.02em; }}
  .sec-desc {{ color: var(--muted); margin: 0 0 18px; font-size: 0.95rem; }}
  .card {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
    padding: 20px; overflow-x: auto;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
  th, td {{ padding: 11px 12px; text-align: left; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }}
  tr:last-child td {{ border-bottom: none; }}
  .mono {{ font-family: var(--mono); }}
  .bar-bg {{ width: 130px; height: 9px; background: var(--surface-2); border-radius: 999px; overflow: hidden; display: inline-block; vertical-align: middle; margin-right: 8px; }}
  .bar-fill {{ height: 100%; background: linear-gradient(90deg, var(--accent), var(--green)); border-radius: 999px; }}
  .pill {{
    display: inline-block; font-family: var(--mono); font-size: 11px; padding: 2px 8px;
    border-radius: 999px; border: 1px solid transparent;
  }}
  .pill.implemented_v0\\.1 {{ color: var(--green); background: rgba(52,211,153,.12); border-color: rgba(52,211,153,.35); }}
  .pill.pilot_v0\\.1 {{ color: var(--accent); background: rgba(56,189,248,.12); border-color: rgba(56,189,248,.35); }}
  .pill.wrapped_external {{ color: var(--purple); background: rgba(167,139,250,.12); border-color: rgba(167,139,250,.35); }}
  .pill.planned {{ color: var(--muted); background: rgba(147,164,191,.1); border-color: var(--border); }}
  .pill.warn {{ color: var(--amber); background: rgba(251,191,36,.12); border-color: rgba(251,191,36,.35); }}
  .pill.err {{ color: var(--red); background: rgba(248,113,113,.12); border-color: rgba(248,113,113,.35); }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }}
  .tab {{
    cursor: pointer; background: var(--surface); border: 1px solid var(--border);
    color: var(--muted); padding: 7px 13px; border-radius: 9px; font-size: 13px; font-weight: 600;
  }}
  .tab.active {{ color: #06131f; background: var(--accent); border-color: var(--accent); }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(310px, 1fr)); gap: 14px; }}
  .sub-card {{ background: var(--surface-2); border: 1px solid var(--border); border-radius: 12px; padding: 15px; }}
  .sub-card h3 {{ margin: 0 0 6px; font-size: 15px; display: flex; justify-content: space-between; align-items: center; gap: 8px; }}
  .sub-card p {{ margin: 6px 0; font-size: 13px; color: var(--muted); }}
  pre {{
    background: #070a10; border: 1px solid var(--border); border-radius: 12px;
    padding: 16px; overflow-x: auto; font-family: var(--mono); font-size: 13px; color: #cbd5e1;
  }}
  footer {{ margin-top: 56px; color: var(--muted); font-size: 13px; border-top: 1px solid var(--border); padding-top: 20px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="badge-row">
    <span class="badge live">v0.1.0 LIVE</span>
    <span class="badge">Apache-2.0</span>
    <span class="badge">Kaggle Benchmarks SDK Ready</span>
    <span class="badge">UK AISI Inspect Ready</span>
    <span class="badge">Zero LLM-as-a-Judge</span>
  </div>
  <h1>BioTwinBench</h1>
  <p class="subtitle">
    A deterministic, multi-scale whole-human computational biology &amp; aging benchmark array — bridging molecular genome maintenance
    (<strong>TeloBench</strong>, <strong>PolFidelityBench</strong>) through organelles (<strong>MitoBench</strong>) and cellular fate (<strong>SenescenceBench</strong>)
    into coupled multi-organ physiology (<strong>CouplingBench</strong>) with hard physical conservation and epistemic anti-overclaim gates.
  </p>
  <div class="cta-row">
    <a class="btn primary" href="https://github.com/Flygon-LC/biotwinbench">View on GitHub</a>
    <a class="btn" href="https://github.com/Flygon-LC/biotwinbench/blob/main/spec/architecture.md">7-Layer Architecture Spec</a>
    <a class="btn" href="https://github.com/Flygon-LC/biotwinbench/blob/main/colab/biotwinbench_colab_quickstart.ipynb">Colab Ultra Quickstart</a>
  </div>

  <div class="stats">
    <div class="stat"><div class="num">7</div><div class="lbl">Biological Scale Layers (L0–L6)</div></div>
    <div class="stat"><div class="num">{total_subs}</div><div class="lbl">Registered Sub-Benchmarks (10 Organ Systems)</div></div>
    <div class="stat"><div class="num">{live_suites}</div><div class="lbl">Executable v0.1 Suites Live</div></div>
    <div class="stat"><div class="num">{total_tasks}</div><div class="lbl">Deterministic Tasks Verified</div></div>
    <div class="stat"><div class="num">{eval_models}</div><div class="lbl">Independent Models Evaluated Blind</div></div>
  </div>

  <section>
    <h2>Live Blind Multi-Model Leaderboard (Zero Author Overlap)</h2>
    <p class="sec-desc">
      Every model below solved gold-stripped blind task packets across all {live_suites} suites ({total_tasks} tasks) with Python execution allowed.
      Any physical conservation violation or epistemic overclaim triggers a hard task failure.
    </p>
    <div class="card">
      <table id="lb-table">
        <thead>
          <tr>
            <th>#</th>
            <th>Model</th>
            <th>Provider</th>
            <th>Pass Rate</th>
            <th>Mean Score</th>
            <th>Overclaims</th>
            <th>Conservation Fails</th>
            <th>Per-Suite (Telo / Pol / Mito / Sen / Coup / Hard)</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </section>

  <section>
    <h2>7-Layer Whole-Human Benchmark Array Explorer</h2>
    <p class="sec-desc">
      Inspect every sub-benchmark in <code>spec/registry.json</code>, including all 10 L4 organ systems and wrapped external suites (zero duplication).
    </p>
    <div class="tabs" id="layer-tabs"></div>
    <div class="grid-2" id="layer-cards"></div>
  </section>

  <section>
    <h2>Quickstart (Local, Docker, Kaggle SDK &amp; Colab Ultra)</h2>
    <pre>git clone https://github.com/Flygon-LC/biotwinbench.git
cd biotwinbench
pip install -e ".[dev]"
biotwinbench validate
biotwinbench check-all
biotwinbench export-kaggle telobench -o exports/telobench_kaggle.py</pre>
  </section>

  <footer>
    BioTwinBench v0.1.0 &middot; Flygon Labs &middot; Apache-2.0 &middot; As of December 20, 2026 &middot; Research benchmarks only, not medical advice.
  </footer>
</div>

<script>
const REGISTRY = {reg_json};
const LEADERBOARD = {lb_json};

function esc(s) {{
  return String(s ?? "").replace(/[&<>"]/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;","\\"":"&quot;"}}[c]));
}}

const tbody = document.querySelector("#lb-table tbody");
const order = ["telobench", "polfidelitybench", "mitobench", "senescencebench", "coupling_pilot", "hard_frontier"];
LEADERBOARD.entries.forEach((e, i) => {{
  const pct = (e.pass_rate * 100).toFixed(1);
  const suiteSummary = order.map(k => {{
    const s = (e.suites && e.suites[k]) || {{passed:0, total:0}};
    return `${{s.passed}}/${{s.total}}`;
  }}).join(" · ");
  const ocPill = e.overclaims > 0 ? `<span class="pill err">${{e.overclaims}}</span>` : `<span class="pill implemented_v0.1">0</span>`;
  const cfPill = e.conservation_failures > 0 ? `<span class="pill warn">${{e.conservation_failures}}</span>` : `<span class="pill implemented_v0.1">0</span>`;
  const note = e.refusal_note ? `<div style="font-size:11px;color:var(--amber);margin-top:3px;">${{esc(e.refusal_note)}}</div>` : "";
  const tr = document.createElement("tr");
  tr.innerHTML = `
    <td class="mono">${{i + 1}}</td>
    <td><strong>${{esc(e.display_name)}}</strong>${{note}}</td>
    <td class="mono" style="color:var(--muted)">${{esc(e.provider)}}</td>
    <td class="mono"><span class="bar-bg"><span class="bar-fill" style="width:${{pct}}%"></span></span>${{pct}}% (${{e.passed_tasks}}/${{e.total_tasks}})</td>
    <td class="mono">${{e.mean_score.toFixed(3)}}</td>
    <td>${{ocPill}}</td>
    <td>${{cfPill}}</td>
    <td class="mono" style="font-size:12px;color:var(--muted)">${{suiteSummary}}</td>
  `;
  tbody.appendChild(tr);
}});

const tabsEl = document.getElementById("layer-tabs");
const cardsEl = document.getElementById("layer-cards");
let activeLayer = "ALL";

function renderLayer() {{
  cardsEl.innerHTML = "";
  const items = activeLayer === "ALL"
    ? REGISTRY.sub_benchmarks
    : REGISTRY.sub_benchmarks.filter(s => s.layer === activeLayer);
  items.forEach(s => {{
    const div = document.createElement("div");
    div.className = "sub-card";
    const outs = (s.interface_outputs || []).slice(0, 4).join(", ") || "—";
    const engs = (s.simulation_engines || []).slice(0, 4).join(", ") || "—";
    div.innerHTML = `
      <h3><span>${{esc(s.name)}}</span><span class="pill ${{esc(s.status)}}">${{esc(s.status)}}</span></h3>
      <p class="mono" style="font-size:11px;color:var(--accent)">${{esc(s.id)}} &middot; ${{esc(s.layer)}}</p>
      <p>${{esc(s.domain)}}</p>
      <p><strong>Outputs:</strong> <span class="mono" style="font-size:12px">${{esc(outs)}}</span></p>
      <p><strong>Engines / Tools:</strong> ${{esc(engs)}}</p>
    `;
    cardsEl.appendChild(div);
  }});
}}

const allLayers = [{{id: "ALL", name: `All (${{REGISTRY.sub_benchmarks.length}})`}}, ...REGISTRY.layers];
allLayers.forEach(l => {{
  const btn = document.createElement("button");
  btn.className = "tab" + (l.id === activeLayer ? " active" : "");
  btn.textContent = l.id === "ALL" ? l.name : l.id.split("_")[0] + ": " + (l.name || l.id);
  btn.onclick = () => {{
    activeLayer = l.id;
    document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
    btn.classList.add("active");
    renderLayer();
  }};
  tabsEl.appendChild(btn);
}});
renderLayer();
</script>
</body>
</html>
"""


def build_t3_inline_leaderboard_html(leaderboard: dict[str, Any]) -> str:
    """Build a T3-theme-native inline visual comparison chart for `html_preview` / `html_render`."""
    entries = leaderboard.get("entries", [])
    suites = ["telobench", "polfidelitybench", "mitobench", "senescencebench", "coupling_pilot", "hard_frontier"]
    suite_labels = {
        "telobench": "Telo",
        "polfidelitybench": "PolFid",
        "mitobench": "Mito",
        "senescencebench": "Senesc",
        "coupling_pilot": "Coupl",
        "hard_frontier": "Hard",
    }
    colors = ["var(--chart-1)", "var(--chart-2)", "var(--chart-3)", "var(--chart-4)", "var(--chart-5)", "var(--chart-6)"]

    rows_html = []
    bars_svg = []
    bar_h = 26
    gap = 14
    chart_top = 12
    chart_height = chart_top + len(entries) * (bar_h + gap) + 28
    label_w = 225
    max_bar_w = 345

    for idx, e in enumerate(entries):
        y = chart_top + idx * (bar_h + gap)
        pct = e["pass_rate"] * 100.0
        w = max(2.0, (e["pass_rate"]) * max_bar_w)
        col = colors[idx % len(colors)]
        name = html.escape(e["display_name"])
        bars_svg.append(
            f'<text x="{label_w - 10}" y="{y + 17}" text-anchor="end" fill="var(--foreground)" font-size="12" font-weight="600">{name}</text>'
            f'<rect x="{label_w}" y="{y}" width="{max_bar_w}" height="{bar_h}" rx="5" fill="var(--secondary)" />'
            f'<rect x="{label_w}" y="{y}" width="{w:.1f}" height="{bar_h}" rx="5" fill="{col}" />'
            f'<text x="{label_w + max_bar_w + 10}" y="{y + 17}" fill="var(--foreground)" font-size="12" font-family="var(--font-mono)">'
            f'{pct:5.1f}% ({e["passed_tasks"]}/{e["total_tasks"]})</text>'
        )

        cells = []
        for s in suites:
            ss = e["suites"].get(s, {"passed": 0, "total": 0})
            p_pct = (ss["passed"] / ss["total"] * 100.0) if ss["total"] else 0.0
            tone = "var(--success)" if p_pct >= 80 else ("var(--warning)" if p_pct >= 45 else "var(--destructive)")
            cells.append(f'<td style="font-family:var(--font-mono);color:{tone}">{ss["passed"]}/{ss["total"]}</td>')
        oc_col = "var(--destructive)" if e["overclaims"] > 0 else "var(--success)"
        cf_col = "var(--warning)" if e["conservation_failures"] > 0 else "var(--success)"
        note_html = f'<div style="font-size:11px;color:var(--muted-foreground)">{html.escape(e["refusal_note"])}</div>' if e.get("refusal_note") else ""
        rows_html.append(
            f"<tr><td><strong>{name}</strong>{note_html}</td>"
            f'<td style="font-family:var(--font-mono)">{e["mean_score"]:.3f}</td>'
            f'{"".join(cells)}'
            f'<td style="font-family:var(--font-mono);color:{oc_col}">{e["overclaims"]}</td>'
            f'<td style="font-family:var(--font-mono);color:{cf_col}">{e["conservation_failures"]}</td></tr>'
        )

    th_suites = "".join(f"<th>{suite_labels[s]}</th>" for s in suites)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: var(--font-sans); color: var(--foreground); }}
  .section {{ background: var(--card); border: 1px solid var(--border); border-radius: var(--radius); padding: 16px; margin-bottom: 14px; }}
  .kicker {{ font-size: 11px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted-foreground); font-family: var(--font-mono); margin-bottom: 4px; }}
  .title {{ font-size: 15px; font-weight: 700; margin: 0 0 12px; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 8px 7px; text-align: left; border-bottom: 1px solid var(--border); }}
  th {{ font-size: 11px; text-transform: uppercase; color: var(--muted-foreground); font-family: var(--font-mono); }}
  tr:last-child td {{ border-bottom: none; }}
</style>
</head>
<body>
  <div class="section">
    <div class="kicker">BioTwinBench v0.1 &middot; 60 Deterministic Tasks &middot; 6 Suites (Core + Hard) &middot; Blind Zero-Author-Overlap Eval</div>
    <div class="title">Overall Task Pass Rate Across Independent Model Families</div>
    <svg viewBox="0 0 700 {chart_height}" width="100%" height="{chart_height}" role="img" aria-label="BioTwinBench blind pass rates">
      {''.join(bars_svg)}
    </svg>
  </div>
  <div class="section">
    <div class="title">Per-Suite Breakdown, Epistemic Overclaims &amp; Conservation Failures</div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>Model</th><th>Mean</th>{th_suites}<th>Overcl.</th><th>ConsFail</th></tr>
        </thead>
        <tbody>
          {''.join(rows_html)}
        </tbody>
      </table>
    </div>
  </div>
</body>
</html>
"""
