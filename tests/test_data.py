from pathlib import Path

import pandas as pd
import pytest

from scm_agents.core.models import Level
from scm_agents.data.base import SCHEMA, TableName
from scm_agents.data.synthetic import SyntheticDataGenerator
from scm_agents.data.views import SupplyChainViews

from .conftest import AS_OF


def test_generator_is_deterministic(config):
    gen = SyntheticDataGenerator(config.data_source.synthetic)
    a = gen.generate()
    b = SyntheticDataGenerator(config.data_source.synthetic).generate()
    pd.testing.assert_frame_equal(a["inventory_snapshot"], b["inventory_snapshot"])
    assert len(gen.planted_anomalies()) > 50 and "planted_anomalies" not in a


def test_no_answer_key_on_disk_and_csv_source(config, source, tmp_path):
    from scm_agents.data.synthetic import CsvDataSource

    folder = source.path
    assert not (folder / "planted_anomalies.csv").exists()
    # a user-supplied folder (no generator settings file) is read as-is and never regenerated
    import shutil

    for t in SCHEMA:
        shutil.copy(folder / f"{t.value}.csv", tmp_path / f"{t.value}.csv")
    own = CsvDataSource(tmp_path)
    assert own.as_of_date() == AS_OF and len(own.fetch("items")) == 40
    (tmp_path / "items.csv").unlink()
    with pytest.raises(FileNotFoundError, match="items.csv"):
        CsvDataSource(tmp_path)


def test_source_schema(source):
    assert source.as_of_date() == AS_OF
    for table, cols in SCHEMA.items():
        df = source.fetch(table)
        assert set(cols) <= set(df.columns), table


def test_fetch_filters(source):
    df = source.fetch(TableName.SALES_HISTORY, {"item_id": ["1001"], "location_id": ["1"]},
                      date_from=AS_OF.replace(day=1), date_to=AS_OF)
    assert set(df.item_id) == {"1001"} and set(df.location_id) == {"1"}
    assert df.date.min() >= pd.Timestamp(AS_OF.replace(day=1))


def test_inventory_view_grains(source, config):
    v = SupplyChainViews(source, config.metrics)
    n_items, n_dcs, n_stores = 40, 3, 18
    assert len(v.inventory_position(Level.ITEM)) == n_items
    assert len(v.inventory_position(Level.ITEM_DC)) == n_items * n_dcs
    store = v.inventory_position(Level.ITEM_STORE)
    assert len(store) == n_items * n_stores
    row = store[store.avg_daily_demand > 0].iloc[0]
    assert abs(row.days_of_supply - round(max(row.on_hand, 0) / row.avg_daily_demand, 1)) < 0.11


def test_dc_id_at_store_level_means_its_stores(source, config):
    v = SupplyChainViews(source, config.metrics)
    df = v.inventory_position(Level.ITEM_STORE, item_ids=["1001"], location_ids=["901"])
    assert len(df) == 6 and sorted(df.location_id, key=int) == [str(i) for i in range(1, 7)]


def test_dc_demand_is_sum_of_its_stores(source, config):
    v = SupplyChainViews(source, config.metrics)
    stores = v.inventory_position(Level.ITEM_STORE, ["1001"], ["902"])
    dc = v.inventory_position(Level.ITEM_DC, ["1001"], ["902"]).iloc[0]
    assert abs(stores.avg_daily_demand.sum() - dc.avg_daily_demand) < 0.01


def test_safety_stock_and_forecast_views(source, config):
    v = SupplyChainViews(source, config.metrics)
    ss = v.safety_stock_position(Level.ITEM_STORE)
    assert (ss.recommended_safety_stock >= 0).all()
    fc = v.forecast_accuracy(Level.ITEM_DC)
    assert {"bias_pct", "wape", "spike_ratio"} <= set(fc.columns) and len(fc) == 120


def test_projection_matches_hand_calculation(source, config):
    v = SupplyChainViews(source, config.metrics)
    p = v.projected_stockouts(Level.ITEM_STORE, ["1001"], ["1"], horizon_days=10)
    row = p.iloc[0]
    fc = source.fetch(TableName.FORECAST, {"item_id": ["1001"], "location_id": ["1"]})
    fc = fc[(fc.date > pd.Timestamp(AS_OF)) & (fc.date <= pd.Timestamp(AS_OF) + pd.Timedelta(days=10))]
    tr = v.in_transit_detail(["1001"], ["1"])
    stock = max(row.on_hand - row.allocated, 0)
    out_day = None
    for d, dem in enumerate(fc.sort_values("date").forecast_units, start=1):
        days = (tr.expected_arrival_date - pd.Timestamp(AS_OF)).dt.days
        days = days.where(days >= 1, config.metrics.overdue_assumed_arrival_days)
        stock += tr.qty[days == d].sum()
        if dem - stock > 0.5 and out_day is None:
            out_day = d
        stock = max(stock - dem, 0)
    expected = float(out_day) if out_day else None
    got = None if pd.isna(row.projected_stockout_day) else float(row.projected_stockout_day)
    assert got == expected


def test_projection_all_levels(source, config):
    v = SupplyChainViews(source, config.metrics)
    for level, n in [(Level.ITEM, 40), (Level.ITEM_DC, 120), (Level.ITEM_STORE, 720)]:
        p = v.projected_stockouts(level)
        assert len(p) == n and (p.projected_units_short >= 0).all()


def test_no_cost_or_price_columns(source):
    """Out-of-stock detection works on units only; no cost or price data is generated or required."""
    for table, cols in SCHEMA.items():
        assert not [c for c in cols if "cost" in c or "price" in c], table
        df = source.fetch(table)
        assert not [c for c in df.columns if "cost" in c or "price" in c], table


def test_time_phased_safety_stock(source, config, tmp_path):
    """safety_stock.csv with a date column: today's row drives current checks, each day's row the projection."""
    import shutil

    from scm_agents.data.synthetic import CsvDataSource

    for t in SCHEMA:
        shutil.copy(source.path / f"{t.value}.csv", tmp_path / f"{t.value}.csv")
    ss = pd.read_csv(tmp_path / "safety_stock.csv", dtype={"item_id": str, "location_id": str})
    days = pd.date_range(pd.Timestamp(AS_OF) - pd.Timedelta(days=3), periods=3 + 365)
    daily = ss.loc[ss.index.repeat(len(days))].reset_index(drop=True)
    daily["date"] = list(days) * len(ss)
    key = (daily.item_id == "1003") & (daily.location_id == "1")
    daily.loc[key & (daily.date < pd.Timestamp(AS_OF)), "safety_stock_units"] = 99   # history: ignored
    daily.loc[key & (daily.date == pd.Timestamp(AS_OF)), "safety_stock_units"] = 2    # today
    daily.loc[key & (daily.date > pd.Timestamp(AS_OF)), "safety_stock_units"] = 2
    daily.loc[key & (daily.date >= pd.Timestamp(AS_OF) + pd.Timedelta(days=5)), "safety_stock_units"] = 50
    daily["date"] = daily.date.dt.strftime("%Y-%m-%d")
    daily.to_csv(tmp_path / "safety_stock.csv", index=False)

    v = SupplyChainViews(CsvDataSource(tmp_path), config.metrics)
    pos = v.inventory_position(Level.ITEM_STORE, item_ids=["1003"], location_ids=["1"]).iloc[0]
    assert pos.safety_stock_units == 2                       # today's value, not history or the future
    ssp = v.safety_stock_position(Level.ITEM_STORE, item_ids=["1003"], location_ids=["1"]).iloc[0]
    assert ssp.safety_stock_units == 2
    proj = v.projected_stockouts(Level.ITEM_STORE, item_ids=["1003"], location_ids=["1"]).iloc[0]
    assert proj.max_safety_stock_horizon == 50               # the step-up on day 5 is seen
    assert proj.projected_below_ss_day <= 5

    # same data without the date column still works (one row per item-location)
    undated = SupplyChainViews(source, config.metrics)
    original = ss[(ss.item_id == "1003") & (ss.location_id == "1")].safety_stock_units.iloc[0]
    assert undated.inventory_position(Level.ITEM_STORE, item_ids=["1003"], location_ids=["1"]).iloc[0].safety_stock_units == original


def test_own_data_with_excel_dates_and_no_recent_sales(config, tmp_path):
    """User-style data: dates saved by Excel as 17/12/26, long numeric ids, no sales in the window."""
    import shutil

    from scm_agents.data.synthetic import CsvDataSource

    for f in Path("data/test").glob("*.csv"):
        shutil.copy(f, tmp_path / f.name)
    for name, col in [("inventory_snapshot", "snapshot_date"), ("in_transit", "ship_date"),
                      ("in_transit", "expected_arrival_date"), ("forecast", "date"), ("sales_history", "date")]:
        df = pd.read_csv(tmp_path / f"{name}.csv", dtype=str)
        df[col] = pd.to_datetime(df[col]).dt.strftime("%d/%m/%y")
        df.to_csv(tmp_path / f"{name}.csv", index=False)
    for name in ["items", "inventory_snapshot", "in_transit", "sales_history", "forecast", "safety_stock"]:
        df = pd.read_csv(tmp_path / f"{name}.csv", dtype=str)
        df["item_id"] = df.item_id.replace("1001", "689796875")
        df.to_csv(tmp_path / f"{name}.csv", index=False)
    pd.read_csv(tmp_path / "sales_history.csv").iloc[0:0].to_csv(tmp_path / "sales_history.csv", index=False)

    src = CsvDataSource(tmp_path)
    assert str(src.as_of_date()) == "2026-12-17"
    v = SupplyChainViews(src, config.metrics)
    pos = v.inventory_position(Level.ITEM_STORE, item_ids=["689796875"], location_ids=["1"])
    assert len(pos) == 1 and pos.iloc[0].on_hand == 29
    for level in Level:
        v.safety_stock_position(level, item_ids=["689796875"])
        v.projected_stockouts(level, item_ids=["689796875"])


def test_items_chamber_is_optional_and_kept(source, tmp_path):
    import shutil

    from scm_agents.data.synthetic import CsvDataSource

    assert "chamber" in source.fetch(TableName.ITEMS).columns           # synthetic data has it
    assert set(source.fetch(TableName.ITEMS).chamber) <= {"Ambient", "Chilled", "Frozen"}
    for f in Path("data/test").glob("*.csv"):
        shutil.copy(f, tmp_path / f.name)
    items = pd.read_csv(tmp_path / "items.csv", dtype=str).drop(columns="chamber")
    items.to_csv(tmp_path / "items.csv", index=False)
    assert "chamber" not in CsvDataSource(tmp_path).fetch(TableName.ITEMS).columns   # still loads without it


def test_production_folder_source(config, tmp_path):
    import shutil

    from scm_agents.data.factory import create_data_source

    for f in Path("data/test").glob("*.csv"):
        shutil.copy(f, tmp_path / f.name)
    cfg = config.model_copy(deep=True)
    cfg.data_source.type = "production"
    cfg.data_source.production.path = str(tmp_path)
    src = create_data_source(cfg)
    assert src.name == "production" and len(src.fetch(TableName.ITEMS)) == 1


def test_shipment_source_comes_from_location_file(tmp_path):
    import shutil

    from scm_agents.data.synthetic import CsvDataSource

    for f in Path("data/test").glob("*.csv"):
        shutil.copy(f, tmp_path / f.name)
    ship = pd.read_csv(tmp_path / "in_transit.csv", dtype=str)
    assert "origin_id" not in ship                                  # the template has no source column
    row = ship.iloc[0].to_dict()
    extra = pd.DataFrame([{**row, "shipment_id": "S2", "destination_id": "901"},      # into the DC: vendor
                          {**row, "shipment_id": "S3", "origin_id": "77"}])           # given source is kept
    pd.concat([ship, extra]).to_csv(tmp_path / "in_transit.csv", index=False)
    t = CsvDataSource(tmp_path).fetch(TableName.IN_TRANSIT).set_index("shipment_id")
    assert t.loc[row["shipment_id"], "origin_id"] == "901"          # store 1's parent DC
    assert t.loc["S2", "origin_id"] is None
    assert t.loc["S3", "origin_id"] == "77"
