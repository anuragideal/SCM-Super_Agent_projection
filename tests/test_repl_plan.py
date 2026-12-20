"""Replenishment plan orders and the plan's own projection (optional tables repl_plan_order, repl_plan_projection)."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from scm_agents.core.models import AgentRequest, Level, Severity
from scm_agents.core.rules import build_rules
from scm_agents.core.runtime import AgentRuntime
from scm_agents.data.synthetic import CsvDataSource
from scm_agents.data.views import SupplyChainViews

AS_OF = date(2026, 12, 17)
# items: 1001 plan covers it, 1002 plan order too late, 1003 plan projection built on stale stock
ITEMS = ["1001", "1002", "1003"]


def _write(folder, with_plan: bool = True):
    days = [AS_OF - timedelta(days=d) for d in range(1, 29)]
    ahead = [AS_OF + timedelta(days=d) for d in range(1, 15)]
    tables = {
        "items": pd.DataFrame({"item_id": ITEMS, "item_name": ["A", "B", "C"], "category": ["Dairy"] * 3,
                               "vendor_lead_time_days": [7] * 3}),
        "locations": pd.DataFrame({"location_id": ["901", "1"], "location_type": ["dc", "store"],
                                   "parent_dc_id": ["", "901"], "region": ["North"] * 2}),
        "sales_history": pd.DataFrame([(d, it, "1", 3) for d in days for it in ITEMS],
                                      columns=["date", "item_id", "location_id", "units"]),
        "forecast": pd.DataFrame([(d, it, "1", 3) for d in ahead for it in ITEMS],
                                 columns=["date", "item_id", "location_id", "forecast_units"]),
        "safety_stock": pd.DataFrame([(it, loc, 0.95, 2, 4, 0.5) for it in ITEMS for loc in ("1", "901")],
                                     columns=["item_id", "location_id", "service_level", "safety_stock_units",
                                              "lead_time_days", "lead_time_std_days"]),
        "in_transit": pd.DataFrame(columns=["shipment_id", "item_id", "destination_id", "qty", "ship_date",
                                            "expected_arrival_date", "status"]),
        # 4 units at the store, 3 sold a day: runs out on day 2 on committed supply alone
        "inventory_snapshot": pd.DataFrame(
            [(AS_OF, it, "1", 4, 0, 0) for it in ITEMS] + [(AS_OF, it, "901", 500, 0, 0) for it in ITEMS],
            columns=["snapshot_date", "item_id", "location_id", "on_hand", "allocated", "on_order"]),
    }
    if with_plan:
        d = lambda n: AS_OF + timedelta(days=n)  # noqa: E731
        tables["repl_plan_order"] = pd.DataFrame([
            ("PO-1", "1001", "1", d(0), d(1), 40, "firm"),       # lands day 1: covers it
            ("PO-2", "1002", "1", d(4), d(8), 40, "planned"),    # lands day 8: too late
            ("PO-3", "1003", "1", d(4), d(8), 40, "planned"),
            ("PO-4", "1001", "1", d(0), d(1), 99, "cancelled"),  # ignored
        ], columns=["plan_order_id", "item_id", "location_id", "order_date", "arrival_date", "qty", "status"])
        proj = []
        for n in range(1, 15):
            proj.append((d(n), "1001", "1", max(0, 4 + 40 - 3 * n)))
            proj.append((d(n), "1002", "1", max(0, 4 - 3 * n) + (40 - 3 * (n - 7) if n >= 8 else 0)))
            proj.append((d(n), "1003", "1", 30 - 3 * n if n < 8 else 30 + 40 - 3 * n))  # plan thinks 30 on hand
        tables["repl_plan_projection"] = pd.DataFrame(
            proj, columns=["date", "item_id", "location_id", "projected_on_hand"])
    for name, df in tables.items():
        df.to_csv(folder / f"{name}.csv", index=False)
    return folder


def _by_item(df):
    return {r.item_id: r for r in df[df.location_id == "1"].itertuples()}


def test_plan_orders_and_projection_in_the_walk(tmp_path):
    p = _by_item(SupplyChainViews(CsvDataSource(_write(tmp_path))).projected_stockouts(Level.ITEM_STORE))
    assert all(r.projected_stockout_day == 2 for r in p.values())     # committed supply alone: out on day 2
    a, b, c = p["1001"], p["1002"], p["1003"]
    assert a.plan_covers_stockout and pd.isna(a.with_plan_stockout_day)
    assert a.next_plan_order_id == "PO-1" and a.plan_order_qty_horizon == 40     # cancelled PO-4 ignored
    assert not b.plan_covers_stockout and b.with_plan_stockout_day == 2 and b.next_plan_order_arrival_day == 8
    assert b.plan_projection_stockout_day == 2                     # the plan itself shows zero on day 2
    assert pd.isna(c.plan_projection_stockout_day) and c.plan_projection_at_our_stockout == 24


def test_plan_tables_are_optional(tmp_path):
    p = _by_item(SupplyChainViews(CsvDataSource(_write(tmp_path, with_plan=False))).projected_stockouts(Level.ITEM_STORE))
    r = p["1001"]
    assert r.projected_stockout_day == 2 and not r.plan_orders_loaded and not r.plan_covers_stockout
    assert not r.plan_projection_loaded and pd.isna(r.plan_projection_stockout_day)


def test_plan_rules(tmp_path):
    from scm_agents.config import RuleConfig
    import scm_agents.agents.inventory  # noqa: F401  registers the rules

    df = SupplyChainViews(CsvDataSource(_write(tmp_path))).projected_stockouts(Level.ITEM_STORE)
    df = df[df.location_id == "1"]
    rules = build_rules([RuleConfig(name="projected_stockout", severity="high"),
                         RuleConfig(name="plan_projected_stockout", severity="high"),
                         RuleConfig(name="plan_projection_mismatch", severity="medium")])
    found = {(a.rule, a.item_id): a for r in rules for a in r.evaluate(df, Level.ITEM_STORE, "inventory")}
    covered = found[("projected_stockout", "1001")]
    assert covered.severity == Severity.MEDIUM and "covers it" in covered.message and "PO-1" in covered.recommended_action
    gap = found[("projected_stockout", "1002")]
    assert gap.severity == Severity.CRITICAL and "does not cover" in gap.message
    assert ("plan_projected_stockout", "1002") in found and ("plan_projected_stockout", "1003") not in found
    assert ("plan_projection_mismatch", "1003") in found and ("plan_projection_mismatch", "1002") not in found
    assert ("plan_projection_mismatch", "1001") not in found


async def test_synthetic_plan_recall(config, source, planted):
    async with AgentRuntime(config, source=source) as rt:
        resp = await rt.agents["inventory"].run(AgentRequest(level=Level.ITEM_STORE))
    by = {(a.rule, a.item_id, a.location_id): a for a in resp.anomalies}
    for rule in ("plan_projected_stockout", "plan_projection_mismatch"):
        want = {(r.item_id, r.location_id) for r in planted[planted.rule == rule].itertuples()}
        assert want and len({k[1:] for k in by if k[0] == rule} & want) / len(want) >= 0.8, rule
    # planted projected stockouts are covered by the synthetic plan, so they come out as medium
    covered = [by.get(("projected_stockout", r.item_id, r.location_id))
               for r in planted[planted.rule == "projected_stockout"].itertuples()]
    covered = [a for a in covered if a]
    assert covered and sum(a.severity == Severity.MEDIUM for a in covered) / len(covered) >= 0.8
