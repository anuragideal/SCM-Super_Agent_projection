from datetime import date

import pandas as pd

from scm_agents.config import BigQueryConfig
from scm_agents.data.base import TableName
from scm_agents.data.bigquery import BigQueryDataSource


def _src(**kw):
    cfg = BigQueryConfig(project="p", dataset="d", tables={"sales_history": "fct_sales"},
                         columns={"sales_history": {"qty_sold": "units", "store_id": "location_id"}}, **kw)
    return BigQueryDataSource(cfg, client=object())


def test_build_query_is_parameterised_and_renamed():
    sql, params = _src().build_query(TableName.SALES_HISTORY, {"item_id": ["SKU-1"], "location_id": ["ST-1"]},
                                     date(2026, 1, 1), date(2026, 1, 31))
    assert "FROM `p.d.fct_sales`" in sql
    assert "qty_sold AS units" in sql and "store_id AS location_id" in sql
    assert "CAST(store_id AS STRING) IN UNNEST(@f1)" in sql
    assert "DATE(date) >= @date_from" in sql and "SKU-1" not in sql
    assert ("f0", "ARRAY<STRING>", ["SKU-1"]) in params and ("date_from", "DATE", date(2026, 1, 1)) in params


def test_fetch_normalises(monkeypatch):
    src = _src()
    raw = pd.DataFrame({"date": ["2026-01-02"], "item_id": [1], "location_id": ["ST-1"], "units": [3]})
    monkeypatch.setattr(src, "_run", lambda sql, params: raw.copy())
    df = src.fetch(TableName.SALES_HISTORY)
    assert df.date.dtype.kind == "M" and df.item_id.iloc[0] == "1"


def test_time_phased_safety_stock_query():
    from scm_agents.config import BigQueryConfig
    from scm_agents.data.bigquery import BigQueryDataSource

    plain = BigQueryDataSource(BigQueryConfig(project="p", dataset="d"), client=object())
    sql, params = plain.build_query(TableName.SAFETY_STOCK, None, date(2026, 1, 1), date(2026, 1, 15))
    assert " date" not in sql.split("FROM")[0] and not params       # no date column, no date filter
    dated = BigQueryDataSource(BigQueryConfig(project="p", dataset="d", optional_columns={"safety_stock": ["date"]}),
                               client=object())
    sql, params = dated.build_query(TableName.SAFETY_STOCK, None, date(2026, 1, 1), date(2026, 1, 15))
    assert "date" in sql.split("FROM")[0] and "DATE(date) >= @date_from" in sql and len(params) == 2
