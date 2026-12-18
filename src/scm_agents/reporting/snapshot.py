"""Leadership snapshot: runs the agents once and rolls their findings up into a handful of KPIs,
a per-DC scorecard, a stockout outlook and the top actions.

Plain-English definitions of every number are in ``docs/how-it-works.md`` (section "Leadership view").
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from scm_agents.core.models import AgentRequest, AgentResponse, Level, Severity

SEVERITY_ORDER = {s.value: s.rank for s in Severity}


#: Most rows kept in each drill-down list on the dashboard.
DETAIL_ROW_LIMIT = 1000


def _df(resp: AgentResponse) -> pd.DataFrame:
    rows = []
    for a in resp.anomalies:
        rows.append({"agent": a.agent, "rule": a.rule, "severity": a.severity.value, "item_id": a.item_id,
                     "location_id": a.location_id, "message": a.message, "root_cause": a.root_cause,
                     "recommended_action": a.recommended_action, "confidence": a.confidence,
                     "reasoned_by": a.reasoned_by, **{f"m_{k}": v for k, v in a.metrics.items()}})
    return pd.DataFrame(rows)


async def build_snapshot(runtime, reason_with_llm: bool = True, top_n: int = 10, per_rule: int = 3) -> dict[str, Any]:
    """Run the agents through ``runtime`` (an entered :class:`AgentRuntime`) and build the snapshot dict."""
    agents = runtime.agents
    tools = runtime.gateway
    req = lambda level, **kw: AgentRequest(level=level, reason_with_llm=reason_with_llm, **kw)  # noqa: E731

    calls = {
        "inventory_store": agents["inventory"].run(req(Level.ITEM_STORE)) if "inventory" in agents else None,
        "inventory_dc": agents["inventory"].run(req(Level.ITEM_DC)) if "inventory" in agents else None,
        "safety_stock": agents["safety_stock"].run(req(Level.ITEM_STORE, params={"consult_peers": False}))
        if "safety_stock" in agents else None,
        "forecast": agents["forecast"].run(req(Level.ITEM_STORE, params={"consult_peers": False}))
        if "forecast" in agents else None,
    }
    names = [k for k, v in calls.items() if v is not None]
    results: dict[str, AgentResponse] = dict(zip(names, await asyncio.gather(*(calls[k] for k in names))))

    proj = pd.DataFrame((await tools.call("get_projected_stockouts", {"level": "item_store"}))["records"])
    locs = pd.DataFrame((await tools.call("get_locations", {}))["records"])
    health = await tools.call("get_data_health", {})
    store_dc = dict(zip(locs[locs.location_type == "store"].location_id, locs[locs.location_type == "store"].parent_dc_id))
    horizon = int(proj.horizon_days.iloc[0]) if len(proj) else 14

    inv = _df(results["inventory_store"]) if "inventory_store" in results else pd.DataFrame()
    inv_dc = _df(results["inventory_dc"]) if "inventory_dc" in results else pd.DataFrame()
    ss = _df(results["safety_stock"]) if "safety_stock" in results else pd.DataFrame()
    fc = _df(results["forecast"]) if "forecast" in results else pd.DataFrame()

    def rule(df: pd.DataFrame, *names: str) -> pd.DataFrame:
        return df[df.rule.isin(names)] if not df.empty else df

    # ---------------------------------------------------------------- KPIs
    proj["available"] = proj.on_hand - proj.allocated
    proj["dc_id"] = proj.location_id.map(store_dc)
    in_stock = proj.available > 0
    oos_now = proj[~in_stock & (proj.avg_daily_demand > 0)]
    projected = rule(inv, "projected_stockout")
    act_now = projected[projected.severity == "critical"] if not projected.empty else projected
    overdue = rule(inv, "overdue_in_transit")
    overstock = rule(inv, "overstock")
    over_units = (overstock.m_on_hand - overstock.m_avg_daily_demand * 60).clip(lower=0) if not overstock.empty else pd.Series(dtype=float)

    kpis = {
        "item_store_combinations": int(len(proj)),
        "in_stock_rate": round(float(in_stock.mean()), 4) if len(proj) else None,
        "out_of_stock_now": int(len(oos_now)),
        "out_of_stock_with_inbound": int(len(rule(inv, "stockout_with_inbound"))),
        "projected_stockouts": int(len(projected)),
        "projected_stockouts_act_now": int(len(act_now)),
        "projected_units_short": round(float(projected.m_projected_units_short.sum()), 0) if not projected.empty else 0,
        "overdue_shipment_units": int(overdue.m_overdue_in_transit_qty.sum()) if not overdue.empty else 0,
        "overstock_positions": int(len(overstock)),
        "overstock_units_above_60d": int(round(float(over_units.sum()))) if not overstock.empty else 0,
        "negative_on_hand": int(len(rule(inv, "negative_on_hand"))),
        "phantom_inventory": int(len(rule(inv, "phantom_inventory"))),
        "dc_store_imbalances": int(len(rule(inv_dc, "dc_store_imbalance"))),
        "safety_stock_too_low": int(len(rule(ss, "safety_stock_too_low"))),
        "safety_stock_too_high": int(len(rule(ss, "safety_stock_too_high"))),
        "forecast_biased": int(len(rule(fc, "forecast_bias"))),
        "demand_spikes": int(len(rule(fc, "demand_spike"))),
    }

    # ---------------------------------------------------------------- outlook: if nobody acts
    outlook_src = proj[in_stock & proj.projected_stockout_day.notna()]
    by_day = outlook_src.groupby("projected_stockout_day").size().reindex(range(1, horizon + 1), fill_value=0)
    as_of = pd.Timestamp(health.get("as_of"))
    outlook = [{"day": int(d), "date": (as_of + pd.Timedelta(days=int(d))).date().isoformat(), "new_stockouts": int(n)}
               for d, n in by_day.items()]

    # ---------------------------------------------------------------- DC scorecard
    dcs = sorted(locs[locs.location_type == "dc"].location_id)
    region = dict(zip(locs.location_id, locs.region))

    def count_store_rule(df, rule_names, dc):
        sub = rule(df, *rule_names)
        return int((sub.location_id.map(store_dc) == dc).sum()) if not sub.empty else 0

    scorecard = []
    for dc in dcs:
        p = proj[proj.dc_id == dc]
        scorecard.append({
            "dc_id": dc,
            "name": dict(zip(locs.location_id, locs.location_name)).get(dc) if "location_name" in locs else None,
            "region": region.get(dc),
            "stores": int(p.location_id.nunique()),
            "in_stock_rate": round(float((p.available > 0).mean()), 4) if len(p) else None,
            "out_of_stock_now": int(((p.available <= 0) & (p.avg_daily_demand > 0)).sum()),
            "projected_stockouts": count_store_rule(inv, ["projected_stockout"], dc),
            "overdue_shipments": count_store_rule(inv, ["overdue_in_transit"], dc),
            "overstock": count_store_rule(inv, ["overstock"], dc),
            "dc_store_imbalances": int((rule(inv_dc, "dc_store_imbalance").location_id == dc).sum()) if not inv_dc.empty else 0,
            "safety_stock_issues": count_store_rule(ss, ["safety_stock_too_low", "below_safety_stock"], dc),
        })

    # ---------------------------------------------------------------- top actions
    everything = pd.concat([d for d in (inv, inv_dc, ss, fc) if not d.empty], ignore_index=True)
    if not everything.empty:
        everything["sev_rank"] = everything.severity.map(SEVERITY_ORDER)
        everything["units_short"] = everything.get("m_projected_units_short", pd.Series(0, index=everything.index)).fillna(0)
        ranked = everything.sort_values(["sev_rank", "units_short"], ascending=False)
        # keep the list varied: at most `per_rule` actions of the same kind
        top = ranked.groupby("rule", sort=False).head(per_rule).head(top_n)
        top_actions = [
            {k: (None if pd.isna(v) else v) for k, v in r.items()}
            for r in top[["severity", "agent", "rule", "item_id", "location_id", "message", "root_cause",
                          "recommended_action", "reasoned_by"]].to_dict("records")
        ]
        by_theme = everything.groupby(["agent", "rule", "severity"]).size().reset_index(name="count") \
            .sort_values(["count"], ascending=False).to_dict("records")
    else:
        top_actions, by_theme = [], []

    # ---------------------------------------------------------------- drill-down lists behind each number
    names = dict(zip(locs.location_id, locs.location_name)) if "location_name" in locs else {}

    def listing(df: pd.DataFrame, cols: dict[str, str], dc_of=None) -> list[dict[str, Any]]:
        """Rows behind a number: item, location, its DC and the columns that explain it (largest first)."""
        if df is None or df.empty:
            return []
        out = df.copy()
        out["dc_id"] = out.location_id.map(dc_of) if dc_of is not None else out.location_id.map(store_dc)
        keep = {"item_id": "item_id", "location_id": "location_id", "dc_id": "dc_id", **cols}
        out = out[[c for c in keep if c in out.columns]].rename(columns=keep)
        out.insert(2, "location_name", out.location_id.map(names) if names else None)
        recs = out.head(DETAIL_ROW_LIMIT).to_dict("records")
        return [{k: (None if not isinstance(v, (list, dict)) and pd.isna(v) else v) for k, v in r.items()} for r in recs]

    inbound = set(zip(rule(inv, "stockout_with_inbound").item_id, rule(inv, "stockout_with_inbound").location_id)) \
        if not inv.empty else set()
    oos = oos_now.assign(stock_on_the_way=[(i, l) in inbound for i, l in zip(oos_now.item_id, oos_now.location_id)])
    msg = {"severity": "severity", "message": "finding"}
    details = {
        "out_of_stock_now": {"title": "Out of stock now", "rows": listing(
            oos.sort_values("avg_daily_demand", ascending=False),
            {"on_hand": "on_hand", "allocated": "allocated", "avg_daily_demand": "avg_daily_demand",
             "stock_on_the_way": "stock_on_the_way"})},
        "projected_stockouts": {"title": "Projected stockouts", "rows": listing(
            projected.sort_values("m_projected_stockout_day") if not projected.empty else projected,
            {**msg, "m_projected_stockout_date": "runs_out_on", "m_projected_units_short": "units_short"})},
        "overdue_shipments": {"title": "Overdue shipments", "rows": listing(
            overdue, {**msg, "m_overdue_in_transit_qty": "overdue_units"})},
        "overstock": {"title": "Overstock", "rows": listing(
            overstock, {**msg, "m_on_hand": "on_hand", "m_avg_daily_demand": "avg_daily_demand"})},
        "safety_stock_issues": {"title": "Safety stock issues", "rows": listing(
            rule(ss, "safety_stock_too_low", "below_safety_stock"), {**msg, "rule": "issue"})},
        "dc_store_imbalances": {"title": "DC-store imbalance", "rows": listing(
            rule(inv_dc, "dc_store_imbalance"), msg, dc_of=lambda x: x)},
    }
    for d in details.values():
        d["limit"] = DETAIL_ROW_LIMIT

    summaries = {k: r.summary for k, r in results.items()}
    errors = sorted({e for r in results.values() for e in r.errors})
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_as_of": health.get("as_of"),
        "data_source": health.get("source"),
        "horizon_days": horizon,
        "kpis": kpis,
        "outlook": outlook,
        "scorecard": scorecard,
        "top_actions": top_actions,
        "details": details,
        "issues_by_theme": by_theme,
        "agent_summaries": summaries,
        "errors": errors,
    }


def executive_summary(snapshot: dict[str, Any]) -> str:
    """Template summary used when no LLM is available."""
    k = snapshot["kpis"]
    worst = min(snapshot["scorecard"], key=lambda r: r["in_stock_rate"] or 1) if snapshot["scorecard"] else None
    parts = [
        f"Store in-stock rate is {k['in_stock_rate']:.1%} across {k['item_store_combinations']:,} item-store "
        f"combinations; {k['out_of_stock_now']} are out of stock today ({k['out_of_stock_with_inbound']} with stock "
        "already on the way).",
        f"{k['projected_stockouts']} more are projected to run out within their replenishment lead time, "
        f"{k['projected_stockouts_act_now']} of them before a normal order could arrive, about "
        f"{k['projected_units_short']:,.0f} units short over the next {snapshot['horizon_days']} days.",
        f"{k['overdue_shipment_units']:,} units are stuck in overdue shipments, and {k['dc_store_imbalances']} "
        "item-DC pairs hold plenty of stock while their stores run low.",
        f"Planning signals: {k['safety_stock_too_low']} safety stock settings are too low, {k['forecast_biased']} "
        f"forecasts are biased and {k['demand_spikes']} demand spikes need confirming.",
    ]
    if worst:
        parts.append(f"{worst['dc_id']} ({worst['region']}) has the lowest in-stock rate at {worst['in_stock_rate']:.1%}.")
    return " ".join(parts)


SUMMARY_PROMPT = """You write the executive summary for a supply chain leadership dashboard.
Using only the JSON snapshot provided, write one paragraph of 4 to 6 plain-English sentences: overall
service level, which items and locations are out of stock or about to run out, the biggest root-cause
themes, and the one or two decisions leadership should push this week. Use the numbers as given. Do not estimate money,
cost, revenue or financial impact. No bullet points, no jargon."""


async def llm_executive_summary(chat_model, snapshot: dict[str, Any]) -> str:
    slim = {k: v for k, v in snapshot.items() if k not in ("outlook",)}
    msg = await chat_model.ainvoke([("system", SUMMARY_PROMPT), ("user", json.dumps(slim, default=str)[:60000])])
    text = msg.text if isinstance(getattr(msg, "text", None), str) else str(msg.content)
    return text.strip()
