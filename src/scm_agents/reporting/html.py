"""Render a leadership snapshot as one self-contained HTML page (no external assets, light + dark)."""

from __future__ import annotations

import html
import json
from typing import Any

SEV_LABEL = {"critical": ("&#9888;", "Critical"), "high": ("&#9650;", "High"), "medium": ("&#9679;", "Medium"),
             "low": ("&#9675;", "Low")}

CSS = """
.viz-root{color-scheme:light;--surface-0:#f7f7f5;--surface-1:#ffffff;--border:#e4e4e0;--grid:#ececea;
--text-primary:#191919;--text-secondary:#666666;--series-1:#257de0;--series-1-hover:#1b64be;
--good:#0aac23;--warning:#fbb315;--serious:#f18a59;--critical:#dc3c3d;
font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;background:var(--surface-0);color:var(--text-primary);margin:0}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-0:#111111;
--surface-1:#191919;--border:#2e2e2e;--grid:#2a2a2a;--text-primary:#efefef;--text-secondary:#9c9c9c;--series-1:#338ced;--series-1-hover:#6aabf1}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-0:#111111;--surface-1:#191919;--border:#2e2e2e;--grid:#2a2a2a;
--text-primary:#efefef;--text-secondary:#9c9c9c;--series-1:#338ced;--series-1-hover:#6aabf1}
.wrap{max-width:1180px;margin:0 auto;padding:28px 24px 48px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:16px;margin:0 0 12px}
.meta{color:var(--text-secondary);font-size:13px}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:18px 20px;margin-top:16px}
.summary{font-size:15px;line-height:1.6}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-top:16px}
.kpi{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:14px 16px}
.kpi .label{color:var(--text-secondary);font-size:12px;text-transform:uppercase;letter-spacing:.04em}
.kpi .value{font-size:28px;font-weight:650;margin-top:4px;font-variant-numeric:tabular-nums}
.kpi .sub{color:var(--text-secondary);font-size:12px;margin-top:2px}
.grid2{display:grid;grid-template-columns:3fr 2fr;gap:16px}@media(max-width:860px){.grid2{grid-template-columns:1fr}}
svg text{fill:var(--text-secondary);font-size:11px}svg .val{fill:var(--text-primary);font-size:11px;font-weight:600}
.bar{fill:var(--series-1)}.bar:hover{fill:var(--series-1-hover)}.gridline{stroke:var(--grid);stroke-width:1}
.axis{stroke:var(--border)}
table{width:100%;border-collapse:collapse;font-size:13px}th{text-align:left;color:var(--text-secondary);font-weight:600;
border-bottom:1px solid var(--border);padding:8px 6px;font-size:12px}td{border-bottom:1px solid var(--grid);padding:8px 6px;vertical-align:top}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.chip{display:inline-flex;align-items:center;gap:4px;font-size:12px;font-weight:600;white-space:nowrap}
.chip i{font-style:normal}.sev-critical i,.st-critical i{color:var(--critical)}.sev-high i,.st-serious i{color:var(--serious)}
.sev-medium i,.st-warning i{color:var(--warning)}.sev-low i,.st-good i{color:var(--good)}
.small{color:var(--text-secondary);font-size:12px}
#tip{position:fixed;pointer-events:none;background:var(--surface-1);color:var(--text-primary);border:1px solid var(--border);
border-radius:6px;padding:6px 8px;font-size:12px;box-shadow:0 4px 14px rgba(0,0,0,.15);display:none;z-index:5}
"""

JS = """
const tip=document.getElementById('tip');
document.querySelectorAll('[data-tip]').forEach(el=>{
 el.addEventListener('mousemove',e=>{tip.textContent=el.dataset.tip;tip.style.display='block';
  tip.style.left=(e.clientX+12)+'px';tip.style.top=(e.clientY+12)+'px'});
 el.addEventListener('mouseleave',()=>tip.style.display='none');});
"""


def _e(v: Any) -> str:
    return html.escape("" if v is None else str(v))


def _money(v: float) -> str:
    return f"${v / 1e6:.1f}M" if v >= 1e6 else f"${v / 1e3:.1f}K" if v >= 1e4 else f"${v:,.0f}"


def _status(rate: float | None) -> str:
    if rate is None:
        return "-"
    cls, icon, label = (("st-good", "&#10003;", "On target") if rate >= 0.97 else
                        ("st-warning", "&#9679;", "Watch") if rate >= 0.93 else ("st-critical", "&#9888;", "Below target"))
    return f'<span class="chip {cls}"><i>{icon}</i>{label}</span>'


def _outlook_chart(outlook: list[dict[str, Any]]) -> str:
    w, h, pad_l, pad_b, pad_t = 640, 240, 36, 30, 16
    n = max(1, len(outlook))
    top = max([o["new_stockouts"] for o in outlook] + [1])
    step = 5 if top <= 30 else 10 if top <= 80 else 25
    ymax = ((top // step) + 1) * step
    bw = (w - pad_l - 8) / n
    y = lambda v: pad_t + (h - pad_t - pad_b) * (1 - v / ymax)  # noqa: E731
    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="New store stockouts per day if nobody acts">']
    for t in range(0, ymax + 1, step):
        parts.append(f'<line class="gridline" x1="{pad_l}" x2="{w - 8}" y1="{y(t):.1f}" y2="{y(t):.1f}"/>'
                     f'<text x="{pad_l - 6}" y="{y(t) + 4:.1f}" text-anchor="end">{t}</text>')
    peak = max(outlook, key=lambda o: o["new_stockouts"]) if outlook else None
    for i, o in enumerate(outlook):
        x = pad_l + i * bw + 1
        bh = max(0.0, y(0) - y(o["new_stockouts"]))
        r = min(4, bh / 2, (bw - 2) / 2)
        tipt = f'Day {o["day"]} ({o["date"]}): {o["new_stockouts"]} item-stores run out'
        if bh > 0:
            parts.append(
                f'<path class="bar" data-tip="{_e(tipt)}" d="M{x:.1f},{y(0):.1f} V{y(0) - bh + r:.1f} '
                f'Q{x:.1f},{y(0) - bh:.1f} {x + r:.1f},{y(0) - bh:.1f} H{x + bw - 2 - r:.1f} '
                f'Q{x + bw - 2:.1f},{y(0) - bh:.1f} {x + bw - 2:.1f},{y(0) - bh + r:.1f} V{y(0):.1f} Z"/>')
        parts.append(f'<rect x="{x:.1f}" y="{pad_t}" width="{bw:.1f}" height="{h - pad_t - pad_b}" fill="transparent" '
                     f'data-tip="{_e(tipt)}"/>')
        if o["day"] in (1, n) or o["day"] % 7 == 0:
            parts.append(f'<text x="{x + bw / 2 - 1:.1f}" y="{h - 10}" text-anchor="middle">D{o["day"]}</text>')
        if peak and o is peak and o["new_stockouts"]:
            parts.append(f'<text class="val" x="{x + bw / 2 - 1:.1f}" y="{y(o["new_stockouts"]) - 5:.1f}" '
                         f'text-anchor="middle">{o["new_stockouts"]}</text>')
    parts.append(f'<line class="axis" x1="{pad_l}" x2="{w - 8}" y1="{y(0):.1f}" y2="{y(0):.1f}"/></svg>')
    return "".join(parts)


def _theme_chart(themes: list[dict[str, Any]], limit: int = 10) -> str:
    agg: dict[str, int] = {}
    for t in themes:
        agg[t["rule"]] = agg.get(t["rule"], 0) + int(t["count"])
    rows = sorted(agg.items(), key=lambda kv: -kv[1])[:limit]
    if not rows:
        return '<p class="small">No issues found.</p>'
    w, rh, lab = 420, 26, 150
    h = rh * len(rows) + 6
    top = max(v for _, v in rows)
    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Issues by type">']
    for i, (name, v) in enumerate(rows):
        y0 = i * rh + 4
        bw = (w - lab - 44) * v / top
        r = min(4, bw / 2)
        label = name.replace("_", " ")
        parts.append(f'<text x="{lab - 8}" y="{y0 + 13}" text-anchor="end">{_e(label)}</text>')
        parts.append(f'<path class="bar" data-tip="{_e(label)}: {v}" d="M{lab},{y0 + 2} H{lab + bw - r:.1f} '
                     f'Q{lab + bw:.1f},{y0 + 2} {lab + bw:.1f},{y0 + 2 + r:.1f} V{y0 + 16 - r:.1f} '
                     f'Q{lab + bw:.1f},{y0 + 16} {lab + bw - r:.1f},{y0 + 16} H{lab} Z"/>')
        parts.append(f'<text class="val" x="{lab + bw + 6:.1f}" y="{y0 + 13}">{v}</text>')
    parts.append("</svg>")
    return "".join(parts)


def render_leadership_html(snapshot: dict[str, Any], summary: str, title: str = "Supply chain health") -> str:
    k = snapshot["kpis"]
    kpis = [
        ("Store in-stock rate", f"{k['in_stock_rate']:.1%}", f"{k['item_store_combinations']:,} item-store combinations"),
        ("Out of stock now", f"{k['out_of_stock_now']}", f"{k['out_of_stock_with_inbound']} have stock on the way"),
        ("Projected stockouts", f"{k['projected_stockouts']}", f"{k['projected_stockouts_act_now']} need action today"),
        ("Inventory cost at risk", _money(k["projected_cost_at_risk"]),
         f"{k['projected_units_short']:,.0f} units short, next {snapshot['horizon_days']} days"),
        ("Units in overdue shipments", f"{k['overdue_shipment_units']:,}", "past ETA, not received"),
        ("Excess stock cost", _money(k["overstock_cost_above_60d"]), f"{k['overstock_positions']} overstocked positions"),
    ]
    tiles = "".join(f'<div class="kpi"><div class="label">{_e(a)}</div><div class="value">{_e(b)}</div>'
                    f'<div class="sub">{_e(c)}</div></div>' for a, b, c in kpis)

    sc_rows = "".join(
        f"<tr><td><b>{_e(r['dc_id'])}</b> <span class='small'>{_e(r['region'])}</span></td>"
        f"<td class='num'>{r['stores']}</td><td class='num'>{(r['in_stock_rate'] or 0):.1%}</td><td>{_status(r['in_stock_rate'])}</td>"
        f"<td class='num'>{r['out_of_stock_now']}</td><td class='num'>{r['projected_stockouts']}</td>"
        f"<td class='num'>{r['overdue_shipments']}</td><td class='num'>{r['dc_store_imbalances']}</td>"
        f"<td class='num'>{r['safety_stock_issues']}</td><td class='num'>{r['overstock']}</td></tr>"
        for r in snapshot["scorecard"]
    )
    act_rows = "".join(
        f"<tr><td><span class='chip sev-{_e(a['severity'])}'><i>{SEV_LABEL[a['severity']][0]}</i>"
        f"{SEV_LABEL[a['severity']][1]}</span></td><td style='white-space:nowrap'><b>{_e(a['item_id'])}</b><br><span class='small'>"
        f"{_e(a['location_id'] or 'network')}</span></td><td>{_e(a['message'])}<br><span class='small'>"
        f"{_e(a['rule'].replace('_', ' '))} &middot; {_e(a['agent'])}</span></td><td>{_e(a['root_cause'])}</td>"
        f"<td>{_e(a['recommended_action'])}</td></tr>"
        for a in snapshot["top_actions"]
    )
    errors = ""
    if snapshot.get("errors"):
        errors = f'<p class="small">Notes: {_e("; ".join(snapshot["errors"]))}</p>'
    data_json = html.escape(json.dumps(snapshot, default=str))
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_e(title)}</title>
<meta name="description" content="Supply chain leadership dashboard generated by the SCM super agent. Shows store in-stock rate, current and projected stockouts, inventory cost at risk, overdue shipments and excess stock, a 14-day stockout outlook chart, a DC scorecard and the top recommended actions.">
<style>{CSS}</style></head>
<body class="viz-root"><div class="wrap">
<h1>{_e(title)}</h1>
<div class="meta">Data as of {_e(snapshot['data_as_of'])} &middot; source: {_e(snapshot['data_source'])} &middot;
generated {_e(snapshot['generated_at'])} by the SCM super agent</div>
<div class="card summary">{_e(summary)}</div>
<div class="kpis">{tiles}</div>
<div class="grid2">
 <div class="card"><h2>If nobody acts: store stockouts starting each day</h2>
  <p class="small">Item-store combinations in stock today whose stock plus shipments already moving runs out on that day
  (next {snapshot['horizon_days']} days). New orders are not counted, so this is the size of the problem to act on.</p>
  {_outlook_chart(snapshot['outlook'])}</div>
 <div class="card"><h2>Issues found, by type</h2>
  <p class="small">All agents, store and DC level.</p>{_theme_chart(snapshot['issues_by_theme'])}</div>
</div>
<div class="card"><h2>DC scorecard</h2>
<table><thead><tr><th>DC</th><th class="num">Stores</th><th class="num">In-stock</th><th>Status</th>
<th class="num">Out now</th><th class="num">Projected out</th><th class="num">Overdue shipments</th>
<th class="num">DC-store imbalance</th><th class="num">Safety stock issues</th><th class="num">Overstock</th></tr></thead>
<tbody>{sc_rows}</tbody></table>
<p class="small">Status: on target at 97% in-stock or better, watch from 93% to 97%, below target under 93%.</p></div>
<div class="card"><h2>Top actions</h2>
<table><thead><tr><th>Severity</th><th>Item / location</th><th>Finding</th><th>Likely cause</th><th>Recommended action</th></tr></thead>
<tbody>{act_rows}</tbody></table></div>
<p class="small">How each number is calculated: see docs/how-it-works.md, section "Leadership view".</p>{errors}
</div><div id="tip"></div>
<script type="application/json" id="snapshot-data">{data_json}</script>
<script>{JS}</script></body></html>"""
