"""Item cross-reference: one repl group holds several WMT items (e.g. premium, organic, regular bananas).

Stores are judged per repl group (stock, sales, forecast, out of stock); DCs plan per WMT item."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pytest

from scm_agents.config import MetricsConfig
from scm_agents.core.models import Level
from scm_agents.data.synthetic import CsvDataSource
from scm_agents.data.views import SupplyChainViews

AS_OF = date(2026, 12, 17)
GROUP = "500"
PREMIUM, ORGANIC, REGULAR = "689796875", "689796876", "689796877"
PLAIN = "1001"  # an item without a repl group behaves as before


def _write(folder, store_inventory_by_item: bool = False):
    days = [AS_OF - timedelta(days=d) for d in range(1, 29)]
    ahead = [AS_OF + timedelta(days=d) for d in range(1, 15)]
    tables = {
        "items": pd.DataFrame({
            "item_id": [PREMIUM, ORGANIC, REGULAR, PLAIN],
            "item_name": ["Banana premium", "Banana organic", "Banana regular", "Milk"],
            "category": ["Produce"] * 3 + ["Dairy"],
            "vendor_lead_time_days": [5, 5, 5, 7],
            "repl_group_id": [GROUP, GROUP, GROUP, ""],
            "vendor_id": ["V1", "V2", "V3", "V4"],
        }),
        "locations": pd.DataFrame({
            "location_id": ["901", "1", "2"], "location_type": ["dc", "store", "store"],
            "parent_dc_id": ["", "901", "901"], "region": ["North"] * 3,
        }),
        # sales are recorded per WMT item: premium 1/day, organic 2/day, regular 5/day at each store
        "sales_history": pd.DataFrame(
            [(d, it, s, u) for d in days for s in ("1", "2")
             for it, u in ((PREMIUM, 1), (ORGANIC, 2), (REGULAR, 5), (PLAIN, 3))],
            columns=["date", "item_id", "location_id", "units"]),
        # forecast is per repl group (8/day per store), plain item per item
        "forecast": pd.DataFrame(
            [(d, it, s, u) for d in ahead for s in ("1", "2") for it, u in ((GROUP, 8), (PLAIN, 3))],
            columns=["date", "item_id", "location_id", "forecast_units"]),
        "safety_stock": pd.DataFrame(
            [(GROUP, "1", 0.95, 10, 2, 0.5), (GROUP, "2", 0.95, 10, 2, 0.5), (PLAIN, "1", 0.95, 6, 2, 0.5),
             (PLAIN, "2", 0.95, 6, 2, 0.5)]
            + [(it, "901", 0.95, 20, 5, 1) for it in (PREMIUM, ORGANIC, REGULAR, PLAIN)],
            columns=["item_id", "location_id", "service_level", "safety_stock_units", "lead_time_days",
                     "lead_time_std_days"]),
        "in_transit": pd.DataFrame(
            [("S1", PREMIUM, "1", 4, AS_OF - timedelta(days=1), AS_OF + timedelta(days=1), "in_transit"),
             ("S2", REGULAR, "1", 6, AS_OF - timedelta(days=1), AS_OF + timedelta(days=1), "in_transit")],
            columns=["shipment_id", "item_id", "destination_id", "qty", "ship_date", "expected_arrival_date",
                     "status"]),
    }
    if store_inventory_by_item:  # store stock given per WMT item: rolled up to the group
        store = [(PREMIUM, "1", 0), (ORGANIC, "1", 0), (REGULAR, "1", 0),
                 (PREMIUM, "2", 20), (ORGANIC, "2", 30), (REGULAR, "2", 50)]
    else:  # store stock given per repl group, the usual way
        store = [(GROUP, "1", 0), (GROUP, "2", 100)]
    rows = [(AS_OF, it, loc, q, 0, 0) for it, loc, q in store]
    rows += [(AS_OF, it, "901", q, 0, 0) for it, q in ((PREMIUM, 10), (ORGANIC, 300), (REGULAR, 200))]
    rows += [(AS_OF, PLAIN, loc, 50, 0, 0) for loc in ("901", "1", "2")]
    tables["inventory_snapshot"] = pd.DataFrame(
        rows, columns=["snapshot_date", "item_id", "location_id", "on_hand", "allocated", "on_order"])
    for name, df in tables.items():
        df.to_csv(folder / f"{name}.csv", index=False)
    return folder


@pytest.fixture(params=[False, True], ids=["store-stock-per-group", "store-stock-per-item"])
def views(tmp_path, request):
    return SupplyChainViews(CsvDataSource(_write(tmp_path, request.param)))


def _row(df, item, loc):
    hit = df[(df.item_id == item) & (df.location_id == loc)]
    assert len(hit) == 1, df[["item_id", "location_id"]]
    return hit.iloc[0]


def test_store_rows_are_per_repl_group(views):
    inv = views.inventory_position(Level.ITEM_STORE)
    assert set(inv.item_id) == {GROUP, PLAIN}
    s1 = _row(inv, GROUP, "1")
    assert s1.on_hand == 0
    assert s1.in_transit_qty == 10                  # premium 4 + regular 6, both into store 1
    assert s1.avg_daily_demand == pytest.approx(8)  # 1 + 2 + 5 per day: WMT item sales rolled up
    assert s1.item_grain == "repl_group" and s1.repl_group_id == GROUP and s1.wmt_items_in_group == 3
    assert _row(inv, GROUP, "2").on_hand == 100
    assert _row(inv, PLAIN, "1").item_grain == "item"


def test_asking_for_a_wmt_item_at_a_store_answers_for_its_repl_group(views):
    inv = views.inventory_position(Level.ITEM_STORE, item_ids=[ORGANIC], location_ids=["1"])
    assert list(inv.item_id) == [GROUP]


def test_dc_rows_stay_per_wmt_item(views):
    inv = views.inventory_position(Level.ITEM_DC)
    assert set(inv.item_id) == {PREMIUM, ORGANIC, REGULAR, PLAIN}
    premium = _row(inv, PREMIUM, "901")
    assert premium.on_hand == 10
    assert premium.avg_daily_demand == pytest.approx(2)    # its own sales at the 2 stores
    assert premium.child_store_on_hand == 100              # store stock of the whole repl group
    assert premium.child_stores_below_ss == 0              # store 1: 0 on hand + 10 in transit = safety stock 10
    assert premium.repl_group_id == GROUP and premium.item_grain == "wmt_item"
    only = views.inventory_position(Level.ITEM_DC, item_ids=[GROUP])
    assert set(only.item_id) == {PREMIUM, ORGANIC, REGULAR}  # a repl group at a DC means its WMT items


def test_store_out_of_stock_is_judged_on_repl_group_stock(views):
    proj = views.projected_stockouts(Level.ITEM_STORE)
    s1, s2 = _row(proj, GROUP, "1"), _row(proj, GROUP, "2")
    assert s1.projected_stockout_day == 2                  # 10 arriving day 1 covers 8, then short on day 2
    assert s2.projected_stockout_day == 13                 # 100 units at 8/day last 12.5 days


def test_dc_projection_splits_group_forecast_by_sales_share(views):
    proj = views.projected_stockouts(Level.ITEM_DC)
    # group forecast 8/day x 2 stores x 14 days = 224, premium sells 1 of every 8 units
    assert _row(proj, PREMIUM, "901").forecast_demand_horizon == pytest.approx(28)
    assert _row(proj, REGULAR, "901").forecast_demand_horizon == pytest.approx(140)
    assert _row(proj, PREMIUM, "901").projected_stockout_day == 6   # 10 units at 2/day
    assert pd.isna(_row(proj, ORGANIC, "901").projected_stockout_day)


def test_network_rows_are_per_repl_group(views):
    inv = views.inventory_position(Level.ITEM)
    g = inv[inv.item_id == GROUP].iloc[0]
    assert g.on_hand == 100 + 10 + 300 + 200
    assert g.avg_daily_demand == pytest.approx(16)


def test_forecast_accuracy_is_per_repl_group(views):
    acc = views.forecast_accuracy(Level.ITEM_DC)
    assert GROUP in set(acc.item_id) and PREMIUM not in set(acc.item_id)


def test_cross_reference_can_be_switched_off(tmp_path):
    v = SupplyChainViews(CsvDataSource(_write(tmp_path)), MetricsConfig(store_item_grain="item"))
    assert not v.grouped
    inv = v.inventory_position(Level.ITEM_STORE)
    assert GROUP in set(inv.item_id) and "repl_group_id" not in inv.columns


def test_equal_split_option(tmp_path):
    v = SupplyChainViews(CsvDataSource(_write(tmp_path)), MetricsConfig(dc_forecast_split="equal"))
    proj = v.projected_stockouts(Level.ITEM_DC)
    assert _row(proj, PREMIUM, "901").forecast_demand_horizon == pytest.approx(224 / 3, abs=0.1)


async def test_agents_end_to_end_with_repl_groups(tmp_path):
    from scm_agents.config import load_config
    from scm_agents.core.models import AgentRequest
    from scm_agents.core.runtime import AgentRuntime

    folder = _write(tmp_path)
    config = load_config(overrides={"llm": {"enabled": False, "extra": {}},
                                    "data_source": {"type": "csv", "csv": {"path": str(folder)}}}, environ={})
    async with AgentRuntime(config, source=CsvDataSource(folder)) as rt:
        inv = rt.agents["inventory"]
        # a repl group number is a known id; at the store the answer is per repl group
        resp = await inv.run(AgentRequest(level=Level.ITEM_STORE, item_ids=[GROUP], location_ids=["1"],
                                          reason_with_llm=False))
        assert not resp.stats.get("not_found")
        pos = resp.stats["positions"]
        assert [p["item_id"] for p in pos] == [GROUP] and pos[0]["repl_group_id"] == GROUP
        assert any(a.item_id == GROUP and a.location_id == "1" for a in resp.anomalies)
        assert "repl group 500 at store 1" in inv.position_text(pos)
        # at the DC the same question is answered per WMT item, each with its vendor
        dc = await inv.run(AgentRequest(level=Level.ITEM_DC, item_ids=[GROUP], reason_with_llm=False))
        assert {p["item_id"] for p in dc.stats["positions"]} == {PREMIUM, ORGANIC, REGULAR}
        assert {p.get("vendor_id") for p in dc.stats["positions"]} == {"V1", "V2", "V3"}
        for agent in ("inventory", "safety_stock", "forecast"):
            for level in Level:
                r = await rt.agents[agent].run(AgentRequest(level=level, reason_with_llm=False))
                assert not r.errors, (agent, level, r.errors)


async def test_dashboard_and_map_with_repl_groups(tmp_path):
    from scm_agents.config import load_config
    from scm_agents.core.runtime import AgentRuntime
    from scm_agents.reporting.network import build_network
    from scm_agents.reporting.snapshot import build_snapshot

    folder = _write(tmp_path)
    config = load_config(overrides={"llm": {"enabled": False, "extra": {}},
                                    "data_source": {"type": "csv", "csv": {"path": str(folder)}}}, environ={})
    async with AgentRuntime(config, source=CsvDataSource(folder)) as rt:
        snap = await build_snapshot(rt, reason_with_llm=False)
        net = await build_network(rt, config)
    assert snap and net


def test_dc_run_out_prorates_group_demand_by_actual_sales_pct(tmp_path):
    """Worked example from docs/how-it-works.md section 12."""
    folder = _write(tmp_path)
    # a second DC whose store has the banana forecast but no banana sales yet, and an item that never sells
    loc = pd.read_csv(folder / "locations.csv", dtype=str)
    loc.loc[len(loc)] = ["902", "dc", None, "South"]
    loc.loc[len(loc)] = ["3", "store", "902", "South"]
    loc.to_csv(folder / "locations.csv", index=False)
    fc = pd.read_csv(folder / "forecast.csv", dtype={"item_id": str, "location_id": str})
    fc = pd.concat([fc, fc[(fc.location_id == "1") & (fc.item_id == GROUP)].assign(location_id="3")])
    fc.to_csv(folder / "forecast.csv", index=False)
    snap = pd.read_csv(folder / "inventory_snapshot.csv", dtype={"item_id": str, "location_id": str})
    snap = pd.concat([snap, snap[snap.location_id == "901"].assign(location_id="902")])
    snap.to_csv(folder / "inventory_snapshot.csv", index=False)
    v = SupplyChainViews(CsvDataSource(folder))

    shares = v.item_sales_shares([GROUP], ["901", "902"]).set_index(["location_id", "item_id"])
    assert shares.loc[("901", PREMIUM)].share == pytest.approx(1 / 8)   # 1 of every 8 bananas sold
    assert shares.loc[("901", REGULAR)].share == pytest.approx(5 / 8)
    assert shares.loc[("901", PREMIUM)].share_basis == "dc_stores"
    assert shares.loc[("902", PREMIUM)].share_basis == "network"        # no sales at DC 902's stores yet
    assert shares.loc[("902", ORGANIC)].share == pytest.approx(2 / 8)

    proj = v.projected_stockouts(Level.ITEM_DC)
    p = _row(proj, PREMIUM, "901")
    assert p.demand_share == pytest.approx(0.125) and p.demand_share_basis == "dc_stores"
    assert _row(proj, PREMIUM, "902").forecast_demand_horizon == pytest.approx(8 * 14 / 8)


def test_wmt_item_with_no_sales_gets_no_dc_demand(tmp_path):
    folder = _write(tmp_path)
    sales = pd.read_csv(folder / "sales_history.csv", dtype={"item_id": str, "location_id": str})
    sales[sales.item_id != PREMIUM].to_csv(folder / "sales_history.csv", index=False)
    proj = SupplyChainViews(CsvDataSource(folder)).projected_stockouts(Level.ITEM_DC)
    assert _row(proj, PREMIUM, "901").forecast_demand_horizon == 0
    assert _row(proj, ORGANIC, "901").demand_share == pytest.approx(2 / 7, abs=1e-3)
