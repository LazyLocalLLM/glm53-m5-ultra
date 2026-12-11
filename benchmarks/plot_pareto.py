"""Render confidence-interval Pareto charts from standalone quality64 evidence JSON:
  Chart 1: Quality (% pass rate +/- 95% Wilson CI) vs Decode Speed (tok/s +/- 95% bootstrap CI)
  Chart 2: Quality (% pass rate +/- 95% Wilson CI) vs Prefill Speed (tok/s +/- 95% bootstrap CI)

Reads benchmarks/evidence/opt-v8b-quality64-pareto.json by default and writes standalone
SVGs and an interactive HTML report with zero external workspace dependencies.
"""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE / "evidence/opt-v8b-quality64-pareto.json"
DEFAULT_OUT_DIR = HERE / "evidence"


def marker_svg(kind, cx, cy, r, fill):
    if kind == "square":
        return f'<rect x="{cx-r:.1f}" y="{cy-r:.1f}" width="{2*r:.1f}" height="{2*r:.1f}" rx="2" fill="{fill}" stroke="#0f172a" stroke-width="1.8"/>'
    if kind == "diamond":
        pts = f"{cx:.1f},{cy-r*1.25:.1f} {cx+r*1.25:.1f},{cy:.1f} {cx:.1f},{cy+r*1.25:.1f} {cx-r*1.25:.1f},{cy:.1f}"
        return f'<polygon points="{pts}" fill="{fill}" stroke="#0f172a" stroke-width="1.8"/>'
    if kind == "triangle":
        pts = f"{cx:.1f},{cy-r*1.25:.1f} {cx+r*1.2:.1f},{cy+r*1.0:.1f} {cx-r*1.2:.1f},{cy+r*1.0:.1f}"
        return f'<polygon points="{pts}" fill="{fill}" stroke="#0f172a" stroke-width="1.8"/>'
    if kind == "star":
        pts = []
        for i in range(10):
            ang = -math.pi / 2 + i * math.pi / 5
            rad = r * 1.45 if i % 2 == 0 else r * 0.65
            pts.append(f"{cx + rad*math.cos(ang):.1f},{cy + rad*math.sin(ang):.1f}")
        return f'<polygon points="{" ".join(pts)}" fill="{fill}" stroke="#0f172a" stroke-width="1.6"/>'
    return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" stroke="#0f172a" stroke-width="1.8"/>'


def render_svg(points, x_kind, mode="combined", title="", x_label="", width=820, height=520):
    pad_l, pad_r, pad_t, pad_b = 76, 42, 62, 74
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    rows = []
    for p in points:
        m = p["modes"][mode]
        if x_kind == "decode":
            x, x_lo, x_hi = m["decode_med"], m["decode_lo"], m["decode_hi"]
        else:
            pf = p["prefill"].get(x_kind)
            if not pf:
                continue
            x, x_lo, x_hi = pf["mean"], pf["lo"], pf["hi"]
        rows.append(dict(p=p, m=m, x=x, x_lo=x_lo, x_hi=x_hi, y=m["quality_pct"], y_lo=m["quality_lo"], y_hi=m["quality_hi"]))

    if not rows:
        return "<svg xmlns='http://www.w3.org/2000/svg' width='820' height='200'><text x='20' y='40'>No data yet</text></svg>"

    xs_all = [r["x_lo"] for r in rows] + [r["x_hi"] for r in rows]
    ys_all = [r["y_lo"] for r in rows] + [r["y_hi"] for r in rows]
    x_span = max(xs_all) - min(xs_all) or 10.0
    x_min = max(0.0, math.floor((min(xs_all) - 0.14 * x_span) / 5.0) * 5.0)
    x_max = math.ceil((max(xs_all) + 0.14 * x_span) / 5.0) * 5.0
    y_min = max(0.0, math.floor((min(ys_all) - 10.0) / 5.0) * 5.0)
    y_max = min(100.0, math.ceil((max(ys_all) + 10.0) / 5.0) * 5.0)

    def sx(v):
        return pad_l + (v - x_min) / (x_max - x_min) * pw

    def sy(v):
        return pad_t + ph - (v - y_min) / (y_max - y_min) * ph

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;background:#0b1120;border-radius:12px;">',
        f'<text x="{pad_l}" y="28" fill="#f8fafc" font-size="16" font-weight="700">{title}</text>',
        f'<text x="{pad_l}" y="47" fill="#94a3b8" font-size="11.5">Error bars: Y = 95% Wilson CI (n={rows[0]["m"]["total"]}), X = 95% bootstrap CI · Upper-right is better</text>',
    ]

    champ_row = next((r for r in rows if r["p"]["id"] == "champion"), None)
    if champ_row:
        by1, by2 = sy(champ_row["y_hi"]), sy(champ_row["y_lo"])
        out.append(f'<rect x="{pad_l}" y="{by1:.1f}" width="{pw}" height="{max(1.0, by2 - by1):.1f}" fill="#f59e0b" fill-opacity="0.08"/>')
        out.append(f'<line x1="{pad_l}" y1="{sy(champ_row["y"]):.1f}" x2="{pad_l+pw}" y2="{sy(champ_row["y"]):.1f}" stroke="#f59e0b" stroke-opacity="0.35" stroke-dasharray="5,5" stroke-width="1.2"/>')
        out.append(f'<text x="{pad_l+8}" y="{by1+13:.1f}" text-anchor="start" fill="#fbbf24" font-size="10.5" opacity="0.85">Champion 95% CI band ({champ_row["y"]:.1f}%)</text>')

    n_y = 6
    for i in range(n_y + 1):
        yv = y_min + (y_max - y_min) * i / n_y
        yy = sy(yv)
        out.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l+pw}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        out.append(f'<text x="{pad_l-10}" y="{yy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{yv:.0f}%</text>')

    n_x = 6
    for i in range(n_x + 1):
        xv = x_min + (x_max - x_min) * i / n_x
        xx = sx(xv)
        out.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t+ph}" stroke="#1e293b" stroke-width="1"/>')
        out.append(f'<text x="{xx:.1f}" y="{pad_t+ph+20}" text-anchor="middle" fill="#94a3b8" font-size="11">{xv:.0f}</text>')

    out.append(f'<line x1="{pad_l}" y1="{pad_t+ph}" x2="{pad_l+pw}" y2="{pad_t+ph}" stroke="#475569" stroke-width="1.5"/>')
    out.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+ph}" stroke="#475569" stroke-width="1.5"/>')
    out.append(f'<text x="{pad_l + pw/2:.1f}" y="{height - 18}" text-anchor="middle" fill="#cbd5e1" font-size="12.5" font-weight="600">{x_label}</text>')
    out.append(f'<text x="20" y="{pad_t + ph/2:.1f}" text-anchor="middle" fill="#cbd5e1" font-size="12.5" font-weight="600" transform="rotate(-90 20 {pad_t + ph/2:.1f})">Quality Pass Rate (%)</text>')

    ordered = sorted(rows, key=lambda r: r["p"]["order"])
    if len(ordered) >= 2:
        pts_str = " ".join(f"{sx(r['x']):.1f},{sy(r['y']):.1f}" for r in ordered)
        out.append(f'<polyline points="{pts_str}" fill="none" stroke="#334155" stroke-width="1.8" stroke-dasharray="3,4"/>')

    for r in ordered:
        p = r["p"]
        cx, cy = sx(r["x"]), sy(r["y"])
        x1, x2 = sx(r["x_lo"]), sx(r["x_hi"])
        y1, y2 = sy(r["y_hi"]), sy(r["y_lo"])
        c = p["color"]
        cap = 4.5
        out.append(f'<line x1="{x1:.1f}" y1="{cy:.1f}" x2="{x2:.1f}" y2="{cy:.1f}" stroke="{c}" stroke-width="2.0" stroke-opacity="0.88"/>')
        out.append(f'<line x1="{x1:.1f}" y1="{cy-cap:.1f}" x2="{x1:.1f}" y2="{cy+cap:.1f}" stroke="{c}" stroke-width="2.0" stroke-opacity="0.88"/>')
        out.append(f'<line x1="{x2:.1f}" y1="{cy-cap:.1f}" x2="{x2:.1f}" y2="{cy+cap:.1f}" stroke="{c}" stroke-width="2.0" stroke-opacity="0.88"/>')
        out.append(f'<line x1="{cx:.1f}" y1="{y1:.1f}" x2="{cx:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="2.0" stroke-opacity="0.88"/>')
        out.append(f'<line x1="{cx-cap:.1f}" y1="{y1:.1f}" x2="{cx+cap:.1f}" y2="{y1:.1f}" stroke="{c}" stroke-width="2.0" stroke-opacity="0.88"/>')
        out.append(f'<line x1="{cx-cap:.1f}" y1="{y2:.1f}" x2="{cx+cap:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="2.0" stroke-opacity="0.88"/>')
        out.append(marker_svg(p["marker"], cx, cy, 7.0, c))

    by_x = sorted(ordered, key=lambda r: (r["x"], r["p"]["order"]))
    placed_boxes = []
    pill_h = 22.0
    for idx, r in enumerate(by_x):
        p = r["p"]
        cx, cy = sx(r["x"]), sy(r["y"])
        lbl = f"{p['short']} ({r['y']:.1f}%, {r['x']:.1f})"
        pill_w = max(116.0, len(lbl) * 6.7 + 16.0)
        top_ys = [pad_t + 16.0, pad_t + 44.0, pad_t + 72.0]
        bot_ys = [pad_t + ph - 16.0, pad_t + ph - 44.0, pad_t + ph - 72.0]
        prefer_top = (idx % 2 == 0)
        y_lanes = (top_ys + bot_ys) if prefer_top else (bot_ys + top_ys)
        x_shifts = [0.0, -35.0, 35.0, -75.0, 75.0, -115.0, 115.0]

        chosen = None
        for ly in y_lanes:
            for dx in x_shifts:
                lx = min(max(cx + dx, pad_l + pill_w / 2.0 + 4.0), pad_l + pw - pill_w / 2.0 - 4.0)
                bx1, by1 = lx - pill_w / 2.0, ly - pill_h / 2.0
                bx2, by2 = lx + pill_w / 2.0, ly + pill_h / 2.0
                if all(bx2 + 6.0 < ox1 or bx1 - 6.0 > ox2 or by2 + 5.0 < oy1 or by1 - 5.0 > oy2 for ox1, oy1, ox2, oy2 in placed_boxes):
                    chosen = (lx, ly, bx1, by1, bx2, by2)
                    break
            if chosen:
                break
        if not chosen:
            lx = min(max(cx, pad_l + pill_w / 2.0 + 4.0), pad_l + pw - pill_w / 2.0 - 4.0)
            ly = top_ys[0]
            chosen = (lx, ly, lx - pill_w / 2.0, ly - pill_h / 2.0, lx + pill_w / 2.0, ly + pill_h / 2.0)

        lx, ly, bx1, by1, bx2, by2 = chosen
        placed_boxes.append((bx1, by1, bx2, by2))
        edge_y = by2 if ly < cy else by1
        c = p["color"]
        out.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{lx:.1f}" y2="{edge_y:.1f}" stroke="{c}" stroke-width="1.15" stroke-opacity="0.65" stroke-dasharray="3,2"/>')
        out.append(f'<rect x="{bx1:.1f}" y="{by1:.1f}" width="{pill_w:.1f}" height="{pill_h:.1f}" rx="5" fill="#0f172a" fill-opacity="0.94" stroke="{c}" stroke-width="1.3"/>')
        out.append(f'<text x="{lx:.1f}" y="{ly+4:.1f}" text-anchor="middle" fill="#f8fafc" font-size="11" font-weight="600">{lbl}</text>')

    out.append("</svg>")
    return "\n".join(out)


def render_outputs(points, out_dir: Path, prefix: str = "opt-v8b"):
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_dec_comb = render_svg(
        points, "decode", "combined",
        "Chart 1: Quality vs Decode Speed (Combined Greedy + Sampled, n=128)",
        "Median Decode Speed (tok/s, 95% bootstrap CI)",
    )
    svg_dec_greedy = render_svg(
        points, "decode", "greedy",
        "Chart 1a: Quality vs Decode Speed (Greedy T=0.0, n=64)",
        "Median Decode Speed (tok/s, 95% bootstrap CI)",
    )
    svg_dec_sampled = render_svg(
        points, "decode", "sampled",
        "Chart 1b: Quality vs Decode Speed (Sampled T=1.0, top_p=0.95, n=64)",
        "Median Decode Speed (tok/s, 95% bootstrap CI)",
    )
    svg_pf_quick = render_svg(
        points, "quick", "combined",
        "Chart 2: Quality vs Prefill Speed (Matched 4K & 32K Suite, n=6)",
        "Mean Cold Prefill Speed (tok/s, 95% bootstrap CI)",
    )
    svg_pf_32 = render_svg(
        points, "ctx32", "combined",
        "Chart 2a: Quality vs 32K Prefill Speed (32K code+prose, n=3)",
        "Mean 32K Cold Prefill Speed (tok/s, 95% bootstrap CI)",
    )
    svg_pf_256 = render_svg(
        points, "ctx256", "combined",
        "Chart 2b: Quality vs 256K Prefill Speed (256K code+prose, n=3)",
        "Mean 256K Cold Prefill Speed (tok/s, 95% bootstrap CI)",
    )

    (out_dir / f"{prefix}-quality-vs-decode.svg").write_text(svg_dec_comb + "\n")
    (out_dir / f"{prefix}-quality-vs-prefill.svg").write_text(svg_pf_quick + "\n")

    rows_html = []
    for p in points:
        mc = p["modes"]["combined"]
        mg = p["modes"]["greedy"]
        ms = p["modes"]["sampled"]
        pq = p["prefill"]["quick"]
        p32 = p["prefill"]["ctx32"]
        p256 = p["prefill"]["ctx256"]
        pq_s = f"{pq['mean']:.1f} [{pq['lo']:.1f}, {pq['hi']:.1f}]" if pq else "—"
        p32_s = f"{p32['mean']:.1f}" if p32 else "—"
        p256_s = f"{p256['mean']:.1f}" if p256 else "—"
        clean_badge = '<span class="ok">clean (0%)</span>' if p["clean"] else f'<span class="warn">{p["throttled_share"]}</span>'
        rows_html.append(f"""<tr>
          <td><span class="dot" style="background:{p['color']}"></span><strong>{p['label']}</strong></td>
          <td><strong>{mc['passed']}/{mc['total']}</strong> ({mc['quality_pct']:.1f}%)<br><span class="ci">[{mc['quality_lo']:.1f}%, {mc['quality_hi']:.1f}%]</span></td>
          <td>{mg['passed']}/{mg['total']} ({mg['quality_pct']:.1f}%)</td>
          <td>{ms['passed']}/{ms['total']} ({ms['quality_pct']:.1f}%)</td>
          <td>W={mc['wins']} L={mc['losses']}<br><strong>p={mc['mcnemar_p']:.3f}</strong></td>
          <td><strong>{mc['decode_med']:.2f}</strong><br><span class="ci">[{mc['decode_lo']:.2f}, {mc['decode_hi']:.2f}]</span></td>
          <td>{mg['decode_med']:.2f} / {ms['decode_med']:.2f}</td>
          <td><strong>{pq_s}</strong></td>
          <td>{p32_s} / {p256_s}</td>
          <td>{clean_badge}</td>
        </tr>""")

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>GLM-5.3 M5 Ultra — Quality vs Speed Pareto Charts (95% CI)</title>
<style>
  body {{ background:#020617; color:#e2e8f0; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; margin:0; padding:28px; }}
  .wrap {{ max-width:1580px; margin:0 auto; }}
  h1 {{ margin:0 0 6px; font-size:24px; color:#f8fafc; }}
  .sub {{ color:#94a3b8; font-size:13.5px; margin-bottom:20px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(720px, 1fr)); gap:20px; margin-bottom:24px; }}
  .card {{ background:#0f172a; border:1px solid #1e293b; border-radius:14px; padding:16px; }}
  .tabs {{ display:flex; gap:8px; margin-bottom:12px; flex-wrap:wrap; }}
  .tab {{ background:#1e293b; color:#cbd5e1; border:none; border-radius:8px; padding:6px 12px; font-size:12px; font-weight:600; cursor:pointer; }}
  .tab.active {{ background:#2563eb; color:#fff; }}
  .panel {{ display:none; }}
  .panel.active {{ display:block; }}
  svg {{ width:100%; height:auto; display:block; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; background:#0f172a; border:1px solid #1e293b; border-radius:12px; overflow:hidden; }}
  th, td {{ padding:10px 12px; border-bottom:1px solid #1e293b; text-align:left; vertical-align:top; }}
  th {{ background:#1e293b; color:#cbd5e1; font-size:11.5px; text-transform:uppercase; letter-spacing:0.04em; }}
  .ci {{ color:#94a3b8; font-size:11.5px; }}
  .dot {{ display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:8px; }}
  .ok {{ color:#34d399; font-weight:600; }}
  .warn {{ color:#fbbf24; font-weight:600; }}
  .foot {{ color:#64748b; font-size:12px; margin-top:16px; line-height:1.5; }}
</style></head>
<body><div class="wrap">
  <h1>GLM-5.3 4-bit on Apple M5 Ultra — Quality vs Speed Frontier (95% Confidence Intervals)</h1>
  <div class="sub">Stratified 64-task unseen holdout (32 function · 16 edit · 8 structured · 8 multilingual) × 2 sampling modes = <strong>128 graded runs/checkpoint</strong> · Matched 4K/32K/256K cold prefill · Max-fan thermal recording.</div>
  <div class="grid">
    <div class="card">
      <div class="tabs" data-group="dec">
        <button class="tab active" onclick="showTab('dec','comb',this)">Combined (n=128)</button>
        <button class="tab" onclick="showTab('dec','greedy',this)">Greedy (n=64)</button>
        <button class="tab" onclick="showTab('dec','sampled',this)">Sampled (n=64)</button>
      </div>
      <div id="dec-comb" class="panel active">{svg_dec_comb}</div>
      <div id="dec-greedy" class="panel">{svg_dec_greedy}</div>
      <div id="dec-sampled" class="panel">{svg_dec_sampled}</div>
    </div>
    <div class="card">
      <div class="tabs" data-group="pf">
        <button class="tab active" onclick="showTab('pf','quick',this)">4K + 32K Suite (n=6)</button>
        <button class="tab" onclick="showTab('pf','ctx32',this)">32K Only (n=3)</button>
        <button class="tab" onclick="showTab('pf','ctx256',this)">256K Only (n=3)</button>
      </div>
      <div id="pf-quick" class="panel active">{svg_pf_quick}</div>
      <div id="pf-ctx32" class="panel">{svg_pf_32}</div>
      <div id="pf-ctx256" class="panel">{svg_pf_256}</div>
    </div>
  </div>
  <table>
    <thead><tr>
      <th>Checkpoint</th>
      <th>Combined Quality (95% Wilson CI)</th>
      <th>Greedy (n=64)</th>
      <th>Sampled (n=64)</th>
      <th>vs Champion (McNemar)</th>
      <th>Decode tok/s (95% CI)</th>
      <th>Greedy / Sampled tok/s</th>
      <th>4K+32K Prefill tok/s (95% CI)</th>
      <th>32K / 256K Prefill</th>
      <th>Thermal</th>
    </tr></thead>
    <tbody>{"".join(rows_html)}</tbody>
  </table>
  <div class="foot">
    <strong>Methodology:</strong> Quality CIs are exact 95% Wilson score intervals. Paired significance uses exact two-sided binomial McNemar tests against frozen Champion (<code>prefill-8192</code>) on the identical 64 tasks × 2 modes (128 paired outcomes; p &gt; 0.05 indicates no statistically significant quality difference). Speed CIs are 95% percentile bootstrap intervals (10,000 resamples, seed=42).
  </div>
</div>
<script>
function showTab(group, key, btn) {{
  btn.parentElement.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  ['comb','greedy','sampled','quick','ctx32','ctx256'].forEach(k => {{
    const el = document.getElementById(group + '-' + k);
    if (el) el.classList.toggle('active', k === key);
  }});
}}
</script>
</body></html>"""
    (out_dir / f"{prefix}-pareto-charts.html").write_text(html)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in", dest="input_json", type=Path, default=DEFAULT_INPUT,
                   help="Path to quality64 Pareto JSON (default: benchmarks/evidence/opt-v8b-quality64-pareto.json)")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                   help="Output directory for generated SVGs and HTML (default: benchmarks/evidence)")
    p.add_argument("--prefix", default="opt-v8b", help="Output filename prefix (default: opt-v8b)")
    args = p.parse_args()

    points = json.loads(args.input_json.read_text())
    render_outputs(points, args.out_dir, prefix=args.prefix)
    print(f"Wrote {len(points)} checkpoints to {args.out_dir / (args.prefix + '-pareto-charts.html')} (+ SVGs)")
    for pt in points:
        mc = pt["modes"]["combined"]
        pq = pt["prefill"]["quick"]
        pf_s = f"{pq['mean']:.1f} [{pq['lo']:.1f}, {pq['hi']:.1f}]" if pq else "n/a"
        print(
            f"  {pt['short']:12s} | Q={mc['passed']}/{mc['total']} ({mc['quality_pct']:.1f}% [{mc['quality_lo']:.1f},{mc['quality_hi']:.1f}], p={mc['mcnemar_p']:.3f}) "
            f"| Dec={mc['decode_med']:.2f} [{mc['decode_lo']:.2f},{mc['decode_hi']:.2f}] | PF={pf_s}"
        )


if __name__ == "__main__":
    main()
