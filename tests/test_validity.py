"""Validity / sourcing drops (optional tables item_validity, validity_items) and the stockouts they cause."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from scm_agents.config import MetricsConfig, load_config
from scm_agents.core.models import AgentRequest, Level, Severity
from scm_agents.core.runtime import AgentRuntime
from scm_agents.data.base import parse_flags
from scm_agents.data.synthetic import CsvDataSource
from scm_agents.data.validity import find_drops
from scm_agents.data.views import SupplyChainViews

AS_OF = date(2026, 12, 17)
LEAD = 4


def ago(n: int) -> date:
    return AS_OF - timedelta(days=n)


def feed(item, off=(), sourcing_off=(), loc="1", days=30, **extra):
    """Daily status rows for the last ``days`` days; ``off`` / ``sourcing_off`` = days ago without validity / sourcing."""
    return [{"date": ago(n), "item_id": item, "location_id": loc, "is_valid": "N" if n in off else "Y",
             "sourcing_active": "N" if n in sourcing_off else "Y", **extra} for n in range(days)]


def write(folder, rows, stock, dc_stock=500, watch=None, groups=None, orders=None, history=None):
    """Store 1 (served by DC 901): each item sells 3 a day with a 4-day lead time and nothing in transit."""
    items = list(stock)
    pairs = [(it, loc) for it in items for loc in ("1", "901")]
    tables = {
        "items": pd.DataFrame({"item_id": items, "item_name": items, "category": "Dairy", "vendor_lead_time_days": 7,
                               **({"repl_group_id": [groups[i] for i in items]} if groups else {})}),
        "locations": pd.DataFrame({"location_id": ["901", "1"], "location_type": ["dc", "store"],
                                   "parent_dc_id": ["", "901"], "region": "North"}),
        "sales_history": pd.DataFrame([(ago(n), it, "1", 3) for n in range(1, 29) for it in items],
                                      columns=["date", "item_id", "location_id", "units"]),
        "forecast": pd.DataFrame([(ago(-n), it, "1", 3) for n in range(1, 15) for it in items],
                                 columns=["date", "item_id", "location_id", "forecast_units"]),
        "safety_stock": pd.DataFrame([(it, loc, 0.95, 2, LEAD, 0.5) for it, loc in pairs],
                                     columns=["item_id", "location_id", "service_level", "safety_stock_units",
                                              "lead_time_days", "lead_time_std_days"]),
        "in_transit": pd.DataFrame(columns=["shipment_id", "item_id", "destination_id", "qty", "ship_date",
                                            "expected_arrival_date", "status"]),
        "inventory_snapshot": pd.DataFrame(
            [(AS_OF, it, loc, stock[it] if loc == "1" else dc_stock, 0, 0) for it, loc in pairs] + (history or []),
            columns=["snapshot_date", "item_id", "location_id", "on_hand", "allocated", "on_order"]),
        "item_validity": pd.DataFrame(rows),
    }
    if watch is not None:
        tables["validity_items"] = pd.DataFrame({"item_id": watch})
    if orders is not None:
        tables["repl_plan_order"] = pd.DataFrame(orders, columns=["plan_order_id", "item_id", "location_id",
                                                                  "order_date", "arrival_date", "qty", "status"])
    for name, df in tables.items():
        df.to_csv(folder / f"{name}.csv", index=False)
    return folder


def views(folder, **metrics) -> SupplyChainViews:
    return SupplyChainViews(CsvDataSource(folder), MetricsConfig(**metrics))


def by_item(df) -> dict:
    return {r.item_id: r for r in df.itertuples()}


async def run_agent(folder, level=Level.ITEM_STORE, agent="sourcing", **request):
    cfg = load_config(overrides={"llm": {"enabled": False}}, environ={})
    async with AgentRuntime(cfg, source=CsvDataSource(folder)) as rt:
        return await rt.agents[agent].run(AgentRequest(level=level, **request))


def rules(resp) -> dict:
    return {(a.rule, a.item_id): a for a in resp.anomalies}


def test_find_drops():
    nan = np.nan
    assert find_drops(np.array([1, 1, 0, 0, 1, 0.0])) == [(2, 3), (5, 5)]
    assert find_drops(np.array([nan, 0, 0, 1, 1])) == []           # being set up, never seen active before
    assert find_drops(np.array([nan, 0, 0])) == [(1, 2)]           # but not orderable today is reported
    assert find_drops(np.array([nan, nan])) == [] == find_drops(np.array([1, 1.0]))


def test_status_active_lost_regained_intermittent(tmp_path):
    rows = (feed("1") + feed("2", off=[0, 1]) + feed("3", off=[3, 4, 5]) + feed("4", off=[8, 9, 11, 12, 13])
            + feed("5", sourcing_off=range(10)) + feed("6", off=[12, 13]))
    p = by_item(views(write(tmp_path, rows, dict.fromkeys("1234567", 100)), validity_regained_days=7).validity.position(Level.ITEM_STORE))
    assert {i: r.supply_status for i, r in p.items()} == {
        "1": "active", "2": "lost", "3": "regained", "4": "regained", "5": "lost", "6": "active", "7": "no_data"}
    assert (p["2"].validity_status, p["2"].sourcing_status) == ("lost", "active")
    assert (p["5"].validity_status, p["5"].sourcing_status, p["5"].drop_cause) == ("active", "lost", "sourcing")
    assert p["2"].last_drop_start == ago(1).isoformat() and p["2"].last_drop_days == 2
    assert p["3"].regained_date == ago(2).isoformat() and p["3"].last_drop_days == 3
    assert p["4"].intermittent and p["4"].drops_in_lookback == 2 and p["4"].typical_drop_days == 2.5
    assert not p["3"].intermittent and p["6"].drops_in_lookback == 1
    # lost 2 days, usual drop 3: back in 2 days, then the 4-day lead time. A long loss has no expected return.
    assert p["2"].expected_regain_day == 2 and p["2"].recovery_day == 6
    assert pd.isna(p["5"].expected_regain_day) and pd.isna(p["5"].recovery_day)
    assert p["1"].recovery_day == LEAD


async def test_rules_link_drops_to_stockouts(tmp_path):
    rows = (feed("1", off=[3, 4, 5]) + feed("2", off=[0, 1]) + feed("3", off=[0, 1]) + feed("4", off=[12, 13])
            + feed("5", off=range(10)) + feed("6", off=[0]) + feed("7"))
    # 1 empty after a drop; 2 empty by day 5, recovery day 6; 3 plenty; 4 empty, drop long over;
    # 5 long loss, runs out day 11; 6 empty, lost only today; 7 empty, never dropped
    stock = {"1": 0, "2": 13, "3": 100, "4": 0, "5": 31, "6": 0, "7": 0}
    found = rules(await run_agent(write(tmp_path, rows, stock)))
    assert set(found) == {("stockout_after_validity_drop", "1"), ("stockout_after_validity_drop", "6"),
                          ("validity_drop_stockout_risk", "2"), ("validity_drop_stockout_risk", "5"),
                          ("sourcing_lost", "3")}
    a = found[("stockout_after_validity_drop", "1")]
    assert a.severity == Severity.CRITICAL and "came back" in a.message and "missing" in a.root_cause
    assert "did not start" in found[("stockout_after_validity_drop", "6")].root_cause   # too recent to be the cause
    risk = found[("validity_drop_stockout_risk", "2")]
    assert risk.severity == Severity.HIGH and "day 5" in risk.message and "before day 6" in risk.message
    assert found[("sourcing_lost", "3")].severity == Severity.LOW                       # short drop, enough stock


async def test_lost_item_blocks_its_planned_orders(tmp_path):
    orders = [("PO-1", "1", "1", AS_OF, ago(-2), 60, "planned"),      # can't be placed: not valid today
              ("PO-2", "1", "1", ago(-2), ago(-6), 60, "planned"),    # valid again on day 2
              ("PO-3", "2", "1", AS_OF, ago(-2), 60, "planned"),      # item 2 is valid
              ("PO-4", "3", "1", ago(1), ago(-2), 60, "released")]    # already sent
    rows = feed("1", off=[0, 1]) + feed("2") + feed("3", off=[0])
    folder = write(tmp_path, rows, {"1": 9, "2": 9, "3": 9}, orders=orders)
    p = by_item(views(folder).projected_stockouts(Level.ITEM_STORE))
    assert p["1"].blocked_plan_orders == 1 and p["1"].blocked_plan_qty == 60 and p["1"].next_plan_order_id == "PO-2"
    assert p["1"].with_plan_stockout_day == 4 and not p["1"].plan_covers_stockout
    assert p["2"].blocked_plan_orders == 0 and p["2"].plan_covers_stockout
    assert p["3"].blocked_plan_orders == 0 and p["3"].plan_covers_stockout
    off = by_item(views(folder, validity_blocks_plan_orders=False).projected_stockouts(Level.ITEM_STORE))
    assert off["1"].plan_covers_stockout and off["1"].blocked_plan_orders == 0
    inv = rules(await run_agent(folder, agent="inventory"))
    a = inv[("projected_stockout", "1")]
    assert a.severity == Severity.CRITICAL and "can't be placed" in a.message
    assert inv[("projected_stockout", "2")].severity == Severity.MEDIUM


async def test_store_uses_its_dc_status_and_dc_stock(tmp_path):
    rows = feed("1", off=[0, 1], loc="901")                           # status kept per DC only
    enough = rules(await run_agent(write(tmp_path, rows, {"1": 4}, dc_stock=500)))
    assert set(enough) == {("sourcing_lost", "1")}                    # the DC can still ship to the store
    empty = rules(await run_agent(write(tmp_path, rows, {"1": 4}, dc_stock=0)))
    assert "at its DC" in empty[("validity_drop_stockout_risk", "1")].message
    p = by_item(views(tmp_path).validity.position(Level.ITEM_STORE))
    assert p["1"].validity_from == "dc" and p["1"].recovery_day == 2 + LEAD + LEAD   # back, vendor->DC, DC->store


def test_status_without_location_applies_everywhere(tmp_path):
    rows = [{k: v for k, v in r.items() if k != "location_id"} for r in feed("1", off=[0])]
    v = views(write(tmp_path, rows, {"1": 50})).validity
    for level in (Level.ITEM_STORE, Level.ITEM_DC, Level.ITEM):
        r = v.position(level).iloc[0]
        assert r.supply_status == "lost", level


def test_item_level_counts_lost_locations(tmp_path):
    rows = feed("1", off=[0], loc="901") + feed("1", loc="1")
    r = views(write(tmp_path, rows, {"1": 50})).validity.position(Level.ITEM).iloc[0]
    assert r.supply_status == "active" and (r.locations_tracked, r.locations_lost) == (2, 1)


async def test_repl_group_is_covered_by_another_valid_item(tmp_path):
    rows = [r for loc in ("1", "901") for r in feed("1", off=[0, 1], loc=loc) + feed("2", loc=loc)]
    folder = write(tmp_path, rows, {"1": 2, "2": 2}, dc_stock=6, groups={"1": "500", "2": "500"})
    v = views(folder).validity
    store = by_item(v.position(Level.ITEM_STORE))
    assert set(store) == {"500"} and store["500"].supply_status == "active"   # item 2 can still be ordered
    dc = by_item(v.position(Level.ITEM_DC))
    assert dc["1"].supply_status == "lost" and dc["1"].other_items_orderable == "2"
    assert dc["2"].supply_status == "active" and pd.isna(dc["2"].other_items_orderable)
    a = rules(await run_agent(folder, Level.ITEM_DC))[("validity_drop_stockout_risk", "1")]
    assert a.severity == Severity.HIGH and "2" in a.recommended_action        # critical without item 2
    both = [r for r in feed("1", off=[0, 1]) + feed("2", off=[0])]
    assert views(write(tmp_path, both, {"1": 2, "2": 2}, groups={"1": "500", "2": "500"})).validity.position(
        Level.ITEM_STORE).iloc[0].supply_status == "lost"


def test_start_file_limits_broad_questions(tmp_path):
    v = views(write(tmp_path, feed("1") + feed("2", off=[0]), {"1": 9, "2": 9}, watch=["1"])).validity
    assert set(by_item(v.position(Level.ITEM_STORE))) == {"1"}
    assert by_item(v.position(Level.ITEM_STORE, ["2"]))["2"].supply_status == "lost"      # asked for by name


def test_item_missing_from_a_daily_file(tmp_path):
    rows = [r for r in feed("1") if r["date"] <= ago(2)] + feed("2")      # item 1 left the file two days ago
    folder = write(tmp_path, rows, {"1": 9, "2": 9, "3": 9}, watch=["1", "2", "3"])
    carry = by_item(views(folder).validity.position(Level.ITEM_STORE))
    assert [carry[i].supply_status for i in "123"] == ["active", "active", "no_data"]
    lost = by_item(views(folder, validity_missing_day="lost").validity.position(Level.ITEM_STORE))
    assert [lost[i].supply_status for i in "123"] == ["lost", "active", "lost"]
    assert lost["1"].last_drop_days == 2


def test_change_log_and_several_sources(tmp_path):
    log = [{"date": ago(n), "item_id": "1", "is_valid": f} for n, f in ((50, "Y"), (6, "N"), (4, "Y"))]
    r = views(write(tmp_path, log, {"1": 50}), validity_carry_days=60).validity.position(Level.ITEM_STORE).iloc[0]
    assert r.supply_status == "regained" and r.last_drop_days == 2 and r.sourcing_status == "no_data"
    two = feed("1", sourcing_off=[0], source_id="V1") + feed("1", source_id="V2")
    assert views(write(tmp_path, two, {"1": 50})).validity.position(Level.ITEM_STORE).iloc[0].supply_status == "active"


def test_past_drops_followed_by_a_stockout(tmp_path):
    empty = {9, 8}                                                    # drop 11-13 days ago emptied the shelf
    history = [(ago(n), "1", "1", 0 if n in empty else 20, 0, 0) for n in range(1, 30)]
    rows = feed("1", off=[2, 3, 11, 12, 13])
    r = views(write(tmp_path, rows, {"1": 50}, history=history)).validity.position(Level.ITEM_STORE).iloc[0]
    assert r.drops_in_lookback == 2 and r.drops_followed_by_stockout == 1
    r = views(write(tmp_path, rows, {"1": 50})).validity.position(Level.ITEM_STORE).iloc[0]
    assert pd.isna(r.drops_followed_by_stockout)                      # today's stock only: unknown


def test_only_the_last_15_days_are_read(tmp_path, monkeypatch):
    v = views(write(tmp_path, feed("1", off=[13, 12, 11]) + feed("2", off=[20, 19, 18]), {"1": 0, "2": 0}))
    seen, fetch = [], v.source.fetch

    def spy(table, filters=None, date_from=None, date_to=None):
        if table == "item_validity":
            seen.append((date_from, date_to))
        return fetch(table, filters, date_from, date_to)

    monkeypatch.setattr(v.source, "fetch", spy)
    p = by_item(v.validity.position(Level.ITEM_STORE))
    assert seen and set(seen) == {(ago(14), AS_OF)}
    assert p["1"].days_since_regained == 10                           # a 3-day drop, one vendor lead time ago
    assert p["2"].drops_in_lookback == 0


def test_parse_flags():
    assert parse_flags(pd.Series(["Y", " no ", "1", 0, True, "Inactive"])).tolist() == [1, 0, 1, 0, 1, 0]
    assert pd.isna(parse_flags(pd.Series([None, ""]))).all()
    with pytest.raises(ValueError, match="item_validity.is_valid.*'maybe'"):
        parse_flags(pd.Series(["Y", "maybe"]), "item_validity.is_valid")


async def test_validity_tables_are_optional(tmp_path):
    folder = write(tmp_path, feed("1"), {"1": 4})
    (folder / "item_validity.csv").unlink()
    resp = await run_agent(folder)
    assert not resp.anomalies and not resp.errors and "no item validity data" in resp.summary
    assert ("projected_stockout", "1") in rules(await run_agent(folder, agent="inventory"))


async def test_synthetic_recall(config, source, planted):
    async with AgentRuntime(config, source=source) as rt:
        found = {(a.rule, a.item_id, a.location_id) for level in (Level.ITEM_STORE, Level.ITEM_DC)
                 for a in (await rt.agents["sourcing"].run(AgentRequest(level=level))).anomalies}
    for rule in ("stockout_after_validity_drop", "validity_drop_stockout_risk", "intermittent_sourcing", "sourcing_lost"):
        want = {(rule, r.item_id, r.location_id) for r in planted[planted.rule == rule].itertuples()}
        assert want and want <= found, rule
