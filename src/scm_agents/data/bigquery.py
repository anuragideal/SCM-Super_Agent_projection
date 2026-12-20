"""Google BigQuery data source.

Physical table names and column renames come from ``data_source.bigquery`` in the config, so
the agents never see warehouse-specific names. All filters are sent as query parameters
(no string concatenation of user values).
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd

from scm_agents.config import BigQueryConfig
from scm_agents.data.base import (DATE_COLUMNS, OPTIONAL_COLUMNS, OPTIONAL_TABLES, SCHEMA, DataSource, Filters,
                                  TableName)


class BigQueryDataSource(DataSource):
    name = "bigquery"

    def __init__(self, cfg: BigQueryConfig, client: Any | None = None):
        self.cfg = cfg
        self._client = client
        self._as_of: date | None = None
        self._locations: pd.DataFrame | None = None

    # lazily import so the package works without google-cloud-bigquery installed
    @property
    def client(self):
        if self._client is None:
            from google.cloud import bigquery

            self._client = bigquery.Client(project=self.cfg.project, location=self.cfg.location)
        return self._client

    def table_ref(self, table: TableName) -> str:
        physical = self.cfg.tables.get(table.value, table.value)
        if physical.count(".") >= 1:
            return f"`{physical}`" if physical.count(".") == 2 else f"`{self.cfg.project}.{physical}`"
        return f"`{self.cfg.project}.{self.cfg.dataset}.{physical}`"

    def _physical(self, table: TableName, logical_col: str) -> str:
        """Physical column name for a logical column (inverse of the rename map)."""
        renames = self.cfg.columns.get(table.value, {})  # physical -> logical
        for physical, logical in renames.items():
            if logical == logical_col:
                return physical
        return logical_col

    def build_query(
        self, table: TableName, filters: Filters | None, date_from: date | None, date_to: date | None
    ) -> tuple[str, list[tuple[str, str, Any]]]:
        """Return (SQL, [(param_name, bq_type, value)]) - kept pure for unit testing."""
        extra = [c for c in self.cfg.optional_columns.get(table.value, []) if c in OPTIONAL_COLUMNS.get(table, {})]
        logical = [*SCHEMA[table], *extra]
        cols = ", ".join(
            f"{self._physical(table, c)} AS {c}" if self._physical(table, c) != c else c for c in logical
        )
        where, params = [], []
        for i, (col, values) in enumerate((filters or {}).items()):
            values = [v for v in (values or []) if v is not None]
            if not values:
                continue
            name = f"f{i}"
            where.append(f"CAST({self._physical(table, col)} AS STRING) IN UNNEST(@{name})")
            params.append((name, "ARRAY<STRING>", [str(v) for v in values]))
        date_col = DATE_COLUMNS.get(table)
        if date_col not in logical:
            date_col = None
        if date_col and date_from is not None:
            where.append(f"DATE({self._physical(table, date_col)}) >= @date_from")
            params.append(("date_from", "DATE", date_from))
        if date_col and date_to is not None:
            where.append(f"DATE({self._physical(table, date_col)}) <= @date_to")
            params.append(("date_to", "DATE", date_to))
        sql = f"SELECT {cols} FROM {self.table_ref(table)}"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += f" LIMIT {int(self.cfg.max_rows)}"
        return sql, params

    def _run(self, sql: str, params: list[tuple[str, str, Any]]) -> pd.DataFrame:
        from google.cloud import bigquery

        qp = []
        for name, typ, value in params:
            if typ.startswith("ARRAY<"):
                qp.append(bigquery.ArrayQueryParameter(name, typ[6:-1], value))
            else:
                qp.append(bigquery.ScalarQueryParameter(name, typ, value))
        job = self.client.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=qp))
        return job.to_dataframe()

    def has_table(self, table) -> bool:
        """Optional tables (replenishment plan) are read only when ``data_source.bigquery.tables`` names them."""
        table = TableName(table)
        return table not in OPTIONAL_TABLES or bool(self.cfg.tables.get(table.value))

    def fetch(self, table, filters: Filters | None = None, date_from=None, date_to=None) -> pd.DataFrame:
        table = TableName(table)
        if not self.has_table(table):
            return self.empty_table(table)
        sql, params = self.build_query(table, filters, date_from, date_to)
        df = self.normalise(table, self._run(sql, params))
        if table == TableName.IN_TRANSIT:
            if self._locations is None:
                self._locations = self.fetch(TableName.LOCATIONS)
            df = self.fill_origin(df, self._locations)
        return df

    def as_of_date(self) -> date:
        if self._as_of is None:
            col = self._physical(TableName.INVENTORY_SNAPSHOT, "snapshot_date")
            df = self._run(f"SELECT MAX(DATE({col})) AS d FROM {self.table_ref(TableName.INVENTORY_SNAPSHOT)}", [])
            self._as_of = pd.Timestamp(df.d.iloc[0]).date()
        return self._as_of
