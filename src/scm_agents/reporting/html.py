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
.link{cursor:pointer}.kpi.link:hover{border-color:var(--series-1)}
.kpi.link .value{color:var(--series-1)}td.link{color:var(--series-1);text-decoration:underline;text-underline-offset:2px}
td.link:hover{color:var(--series-1-hover)}.kpi .go{float:right;color:var(--series-1);font-size:12px}
#drill{position:fixed;inset:0;background:rgba(0,0,0,.35);display:none;z-index:10;align-items:flex-start;justify-content:center;padding:40px 16px}
#drill .box{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;max-width:1100px;width:100%;
max-height:calc(100vh - 80px);display:flex;flex-direction:column;box-shadow:0 10px 40px rgba(0,0,0,.25)}
#drill .head{display:flex;gap:12px;align-items:center;padding:14px 18px;border-bottom:1px solid var(--border)}
#drill .head h2{margin:0;flex:1}#drill .body{overflow:auto;padding:0 18px 14px}
#drill button{font:inherit;border:1px solid var(--border);background:var(--surface-1);color:var(--text-primary);border-radius:8px;padding:5px 12px;cursor:pointer}
#drill thead th{position:sticky;top:0;background:var(--surface-1)}
a.item{color:var(--series-1);cursor:pointer;text-decoration:underline;text-underline-offset:2px}
#tip{position:fixed;pointer-events:none;background:var(--surface-1);color:var(--text-primary);border:1px solid var(--border);
border-radius:6px;padding:6px 8px;font-size:12px;box-shadow:0 4px 14px rgba(0,0,0,.15);display:none;z-index:5}
"""

JS = """
const DATA=JSON.parse(document.getElementById('snapshot-data').textContent);
const esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const LABEL={item_id:'Item',location_id:'Location',location_name:'Name',dc_id:'DC',severity:'Severity',finding:'Finding',
 on_hand:'On hand',allocated:'Allocated',avg_daily_demand:'Avg daily demand',stock_on_the_way:'Stock on the way',
 runs_out_on:'Runs out on',units_short:'Units short',overdue_units:'Overdue units',issue:'Issue'};
const NUM=new Set(['on_hand','allocated','avg_daily_demand','units_short','overdue_units']);
let current=null;
function fmt(k,v){if(v===null||v===undefined||v==='')return '–';if(v===true)return 'yes';if(v===false)return 'no';
 if(NUM.has(k)&&typeof v==='number')return Number.isInteger(v)?v.toLocaleString():v.toLocaleString(undefined,{maximumFractionDigits:1});
 if(k==='issue')return esc(String(v).replace(/_/g,' '));return esc(v);}
function question(r){const at=r.location_id?(r.location_id===r.dc_id?` at DC ${r.location_id}`:` at store ${r.location_id}`):'';
 return `What is the stock level of item ${r.item_id}${at}?`;}
function openDrill(key,dc){const d=(DATA.details||{})[key];if(!d)return;
 let rows=d.rows;if(dc)rows=rows.filter(r=>r.dc_id===dc);
 const cols=rows.length?Object.keys(rows[0]).filter(c=>c!=='dc_id'||!dc).filter(c=>rows.some(r=>r[c]!==null&&r[c]!==undefined)):[];
 current={rows,cols,name:key+(dc?'_dc'+dc:'')};
 document.getElementById('drillTitle').textContent=d.title+(dc?' · DC '+dc:'')+` (${rows.length}${d.rows.length>=d.limit?'+':''})`;
 const inChat=window.parent!==window;
 document.getElementById('drillBody').innerHTML=rows.length?`<table><thead><tr>${cols.map(c=>`<th class="${NUM.has(c)?'num':''}">${esc(LABEL[c]||c)}</th>`).join('')}</tr></thead><tbody>`+
  rows.map((r,i)=>`<tr>${cols.map(c=>`<td class="${NUM.has(c)?'num':''}">${c==='item_id'&&inChat?`<a class="item" data-i="${i}" title="Ask the chat about this item">${fmt(c,r[c])}</a>`:fmt(c,r[c])}</td>`).join('')}</tr>`).join('')+
  `</tbody></table>`+(d.rows.length>=d.limit?`<p class="small">Showing the first ${d.limit} rows.</p>`:''):'<p class="small" style="padding:14px 0">Nothing here.</p>';
 document.querySelectorAll('#drillBody a.item').forEach(a=>a.onclick=()=>window.parent.postMessage({scmAsk:question(rows[+a.dataset.i])},'*'));
 document.getElementById('drill').style.display='flex';}
function closeDrill(){document.getElementById('drill').style.display='none';}
function downloadCsv(){if(!current)return;const q=v=>{v=v??'';v=String(v);return /[",\\n]/.test(v)?'"'+v.replace(/"/g,'""')+'"':v};
 const csv=[current.cols.join(','),...current.rows.map(r=>current.cols.map(c=>q(r[c])).join(','))].join('\\n');
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));a.download=current.name+'.csv';a.click();}
document.querySelectorAll('[data-detail]').forEach(el=>el.addEventListener('click',()=>openDrill(el.dataset.detail,el.dataset.dc)));
document.getElementById('drill').addEventListener('click',e=>{if(e.target.id==='drill')closeDrill()});
document.addEventListener('keydown',e=>{if(e.key==='Escape')closeDrill()});
const tip=document.getElementById('tip');
document.querySelectorAll('[data-tip]').forEach(el=>{
 el.addEventListener('mousemove',e=>{tip.textContent=el.dataset.tip;tip.style.display='block';
  tip.style.left=(e.clientX+12)+'px';tip.style.top=(e.clientY+12)+'px'});
 el.addEventListener('mouseleave',()=>tip.style.display='none');});
"""


def _e(v: Any) -> str:
    return html.escape("" if v is None else str(v))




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
        ("Store in-stock rate", f"{k['in_stock_rate']:.1%}", f"{k['item_store_combinations']:,} item-store combinations",
         "out_of_stock_now"),
        ("Out of stock now", f"{k['out_of_stock_now']}", f"{k['out_of_stock_with_inbound']} have stock on the way",
         "out_of_stock_now"),
        ("Projected stockouts", f"{k['projected_stockouts']}", f"{k['projected_stockouts_act_now']} need action today",
         "projected_stockouts"),
        ("Projected units short", f"{k['projected_units_short']:,.0f}",
         f"across projected stockouts, next {snapshot['horizon_days']} days", "projected_stockouts"),
        ("Units in overdue shipments", f"{k['overdue_shipment_units']:,}", "past ETA, not received", "overdue_shipments"),
        ("Excess units above 60 days", f"{k['overstock_units_above_60d']:,}", f"{k['overstock_positions']} overstocked positions",
         "overstock"),
    ]
    details = snapshot.get("details") or {}

    def tile(label: str, value: str, sub: str, key: str) -> str:
        if key in details:
            return (f'<div class="kpi link" data-detail="{key}" role="button" tabindex="0" title="Show the items">'
                    f'<span class="go">List &rsaquo;</span><div class="label">{_e(label)}</div><div class="value">{_e(value)}</div>'
                    f'<div class="sub">{_e(sub)}</div></div>')
        return f'<div class="kpi"><div class="label">{_e(label)}</div><div class="value">{_e(value)}</div><div class="sub">{_e(sub)}</div></div>'

    tiles = "".join(tile(*x) for x in kpis)

    def cell(value: Any, key: str, dc: Any) -> str:
        if key in details and value:
            return (f"<td class='num link' data-detail='{key}' data-dc='{_e(dc)}' title='Show the items'>{_e(value)}</td>")
        return f"<td class='num'>{_e(value)}</td>"

    sc_rows = "".join(
        f"<tr><td><b>{_e(r.get('name') or r['dc_id'])}</b> <span class='small'>"
        f"{_e(r['dc_id']) + ' &middot; ' if r.get('name') else ''}{_e(r['region'])}</span></td>"
        f"<td class='num'>{r['stores']}</td><td class='num'>{(r['in_stock_rate'] or 0):.1%}</td><td>{_status(r['in_stock_rate'])}</td>"
        + cell(r['out_of_stock_now'], "out_of_stock_now", r['dc_id'])
        + cell(r['projected_stockouts'], "projected_stockouts", r['dc_id'])
        + cell(r['overdue_shipments'], "overdue_shipments", r['dc_id'])
        + cell(r['dc_store_imbalances'], "dc_store_imbalances", r['dc_id'])
        + cell(r['safety_stock_issues'], "safety_stock_issues", r['dc_id'])
        + cell(r['overstock'], "overstock", r['dc_id']) + "</tr>"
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
    # raw JSON inside <script type="application/json">: only "</" has to be escaped
    data_json = json.dumps(snapshot, default=str).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_e(title)}</title>
<meta name="description" content="Supply chain leadership dashboard generated by the SCM super agent. Shows store in-stock rate, current and projected stockouts, projected units short, overdue shipments and excess stock, a 14-day stockout outlook chart, a DC scorecard and the top recommended actions.">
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
<p class="small">Click a blue number to see the items behind it. Status: on target at 97% in-stock or better, watch from 93% to 97%, below target under 93%.</p></div>
<div class="card"><h2>Top actions</h2>
<table><thead><tr><th>Severity</th><th>Item / location</th><th>Finding</th><th>Likely cause</th><th>Recommended action</th></tr></thead>
<tbody>{act_rows}</tbody></table></div>
<p class="small">How each number is calculated: see docs/how-it-works.md, section "Leadership view".</p>{errors}
</div><div id="tip"></div>
<div id="drill"><div class="box"><div class="head"><h2 id="drillTitle"></h2>
<button onclick="downloadCsv()">Download CSV</button><button onclick="closeDrill()">Close</button></div>
<div class="body" id="drillBody"></div></div></div>
<script type="application/json" id="snapshot-data">{data_json}</script>
<script>{JS}</script></body></html>"""
