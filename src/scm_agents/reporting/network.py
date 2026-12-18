"""Stock status of every DC and store, for the map view.

For each item at a location the projection (on hand + shipments on the way - forecast demand) gives one of:

* ``out``      - out of stock now: nothing available and the item sells there,
* ``critical`` - in stock, but runs out before a new order could arrive (within the lead time),
* ``at_risk``  - in stock, but runs out within the lead time plus the review buffer,
* ``ok``       - none of the above.

A location is **red** when any of its items is ``out`` or ``critical``, **amber** when any is ``at_risk``,
**green** otherwise. These are the same thresholds the Inventory agent's projected-stockout rule uses.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from scm_agents.config import AppConfig

STATUS_RANK = {"ok": 0, "at_risk": 1, "critical": 2, "out": 3}
COLOR = {"ok": "green", "at_risk": "amber", "critical": "red", "out": "red"}


def _rule_params(cfg: AppConfig) -> dict[str, Any]:
    params = {"review_buffer_days": 2, "min_units_short": 1, "default_lead_time_days": 3}
    agent = cfg.agents.get("inventory") if isinstance(cfg.agents, dict) else None
    for rule in getattr(agent, "rules", []) or []:
        if rule.name == "projected_stockout":
            params.update(rule.params)
    return params


def classify(proj: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    """Add ``status`` (out / critical / at_risk / ok) to each item-location row of a projection."""
    df = proj.copy()
    if df.empty:
        df["status"] = pd.Series(dtype=object)
        return df
    num = lambda c: pd.to_numeric(df.get(c), errors="coerce")  # noqa: E731
    available = num("on_hand").fillna(0) - num("allocated").fillna(0)
    demand = num("avg_daily_demand").fillna(0)
    day = num("projected_stockout_day")
    lt = num("lead_time_days").fillna(params["default_lead_time_days"])
    short = num("projected_units_short").fillna(0)
    soon = day.notna() & (short >= params["min_units_short"])
    df["status"] = "ok"
    df.loc[soon & (day <= lt + params["review_buffer_days"]), "status"] = "at_risk"
    df.loc[soon & (day <= lt), "status"] = "critical"
    df.loc[(available <= 0) & (demand > 0), "status"] = "out"
    return df


def _items(df: pd.DataFrame, limit: int) -> list[dict[str, Any]]:
    bad = df[df.status != "ok"].copy()
    bad["rank"] = bad.status.map(STATUS_RANK)
    bad = bad.sort_values(["rank", "projected_stockout_day"], ascending=[False, True], na_position="last")
    cols = ["item_id", "status", "on_hand", "allocated", "avg_daily_demand", "projected_stockout_day",
            "projected_stockout_date", "lead_time_days"]
    out = []
    for r in bad[[c for c in cols if c in bad]].head(limit).to_dict("records"):
        out.append({k: (None if isinstance(v, float) and pd.isna(v) else v) for k, v in r.items()})
    return out


def _summary(df: pd.DataFrame, limit: int) -> dict[str, Any]:
    counts = df.status.value_counts().to_dict() if len(df) else {}
    worst = max(counts, key=lambda s: STATUS_RANK[s]) if counts else "ok"
    return {
        "status": COLOR[worst],
        "items": int(len(df)),
        "out_of_stock": int(counts.get("out", 0)),
        "critical": int(counts.get("critical", 0)),
        "at_risk": int(counts.get("at_risk", 0)),
        "problem_items": _items(df, limit),
    }


def _num(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(f) else f


async def build_network(runtime, cfg: AppConfig, item_limit: int = 15) -> dict[str, Any]:
    """Every DC with its stores, their stock status, region and coordinates (when the location file has them)."""
    tools = runtime.gateway
    locs_r, store_r, dc_r, health = await asyncio.gather(
        tools.call("get_locations", {}),
        tools.call("get_projected_stockouts", {"level": "item_store"}),
        tools.call("get_projected_stockouts", {"level": "item_dc"}),
        tools.call("get_data_health", {}),
    )
    params = _rule_params(cfg)
    locs = pd.DataFrame(locs_r["records"])
    stores_p = classify(pd.DataFrame(store_r["records"]), params)
    dcs_p = classify(pd.DataFrame(dc_r["records"]), params)
    by_store = {k: g for k, g in stores_p.groupby("location_id")} if len(stores_p) else {}
    by_dc = {k: g for k, g in dcs_p.groupby("location_id")} if len(dcs_p) else {}
    empty = classify(pd.DataFrame(), params)

    def place(r: dict[str, Any]) -> dict[str, Any]:
        lat, lon = _num(r.get("latitude")), _num(r.get("longitude"))
        name = r.get("location_name")
        return {
            "location_id": str(r["location_id"]),
            "name": None if name is None or (isinstance(name, float) and pd.isna(name)) else str(name),
            "region": r.get("region") or "Unassigned",
            "latitude": lat,
            "longitude": lon,
        }

    dcs_out = []
    for r in locs[locs.location_type == "dc"].to_dict("records") if len(locs) else []:
        dc = place(r)
        stores = []
        for s in locs[(locs.location_type == "store") & (locs.parent_dc_id == r["location_id"])].to_dict("records"):
            stores.append({**place(s), **_summary(by_store.get(s["location_id"], empty), item_limit)})
        own = _summary(by_dc.get(r["location_id"], empty), item_limit)
        dcs_out.append({
            **dc, **own,
            "stores": sorted(stores, key=lambda x: (-STATUS_RANK_COLOR[x["status"]], x["location_id"])),
            "stores_red": sum(s["status"] == "red" for s in stores),
            "stores_amber": sum(s["status"] == "amber" for s in stores),
        })
    regions = sorted({d["region"] for d in dcs_out})
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_as_of": health.get("as_of"),
        "rules": params,
        "regions": regions,
        "dcs": sorted(dcs_out, key=lambda d: (d["region"], d["location_id"])),
    }


STATUS_RANK_COLOR = {"green": 0, "amber": 1, "red": 2}
