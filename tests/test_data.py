import pandas as pd

from scm_agents.core.models import Level
from scm_agents.data.base import SCHEMA, TableName
from scm_agents.data.synthetic import SyntheticDataGenerator
from scm_agents.data.views import SupplyChainViews

from .conftest import AS_OF


def test_generator_is_deterministic(config):
    a = SyntheticDataGenerator(config.data_source.synthetic).generate()
    b = SyntheticDataGenerator(config.data_source.synthetic).generate()
    pd.testing.assert_frame_equal(a["inventory_snapshot"], b["inventory_snapshot"])
    assert len(a["planted_anomalies"]) > 50


def test_source_schema(source):
    assert source.as_of_date() == AS_OF
    for table, cols in SCHEMA.items():
        df = source.fetch(table)
        assert set(cols) <= set(df.columns), table


def test_fetch_filters(source):
    df = source.fetch(TableName.SALES_HISTORY, {"item_id": ["SKU-0001"], "location_id": ["ST-0101"]},
                      date_from=AS_OF.replace(day=1), date_to=AS_OF)
    assert set(df.item_id) == {"SKU-0001"} and set(df.location_id) == {"ST-0101"}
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
    df = v.inventory_position(Level.ITEM_STORE, item_ids=["SKU-0001"], location_ids=["DC-01"])
    assert len(df) == 6 and all(df.location_id.str.startswith("ST-01"))


def test_dc_demand_is_sum_of_its_stores(source, config):
    v = SupplyChainViews(source, config.metrics)
    stores = v.inventory_position(Level.ITEM_STORE, ["SKU-0001"], ["DC-02"])
    dc = v.inventory_position(Level.ITEM_DC, ["SKU-0001"], ["DC-02"]).iloc[0]
    assert abs(stores.avg_daily_demand.sum() - dc.avg_daily_demand) < 0.01


def test_safety_stock_and_forecast_views(source, config):
    v = SupplyChainViews(source, config.metrics)
    ss = v.safety_stock_position(Level.ITEM_STORE)
    assert (ss.recommended_safety_stock >= 0).all()
    fc = v.forecast_accuracy(Level.ITEM_DC)
    assert {"bias_pct", "wape", "spike_ratio"} <= set(fc.columns) and len(fc) == 120
