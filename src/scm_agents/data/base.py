"""Abstract data source.

A data source only knows how to *fetch filtered rows* of the seven logical tables below.
All supply chain logic (aggregation to item / item-store / item-DC, days of supply,
forecast accuracy ...) lives in :class:`scm_agents.data.views.SupplyChainViews`, so a new
backend (Snowflake, Postgres, an API) only has to implement :meth:`DataSource.fetch`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date
from enum import Enum
from typing import Any, Iterable

import pandas as pd


class TableName(str, Enum):
    ITEMS = "items"
    LOCATIONS = "locations"
    INVENTORY_SNAPSHOT = "inventory_snapshot"
    IN_TRANSIT = "in_transit"
    SALES_HISTORY = "sales_history"
    FORECAST = "forecast"
    SAFETY_STOCK = "safety_stock"


#: Logical schema every source must return (column -> description).
SCHEMA: dict[TableName, dict[str, str]] = {
    TableName.ITEMS: {
        "item_id": "SKU identifier",
        "item_name": "Description",
        "category": "Merchandise category",
        "vendor_lead_time_days": "Vendor -> DC lead time",
    },
    TableName.LOCATIONS: {
        "location_id": "Store or DC identifier",
        "location_type": "'store' or 'dc'",
        "parent_dc_id": "Serving DC for a store (null for DCs)",
        "region": "Region name",
    },
    TableName.INVENTORY_SNAPSHOT: {
        "snapshot_date": "Date of the snapshot",
        "item_id": "SKU",
        "location_id": "Store or DC",
        "on_hand": "Units physically on hand",
        "allocated": "Units reserved / allocated",
        "on_order": "Units on open purchase/transfer orders not yet shipped",
    },
    TableName.IN_TRANSIT: {
        "shipment_id": "Shipment / ASN id",
        "item_id": "SKU",
        "origin_id": "Vendor or DC",
        "destination_id": "Receiving store or DC",
        "qty": "Units shipped",
        "ship_date": "Ship date",
        "expected_arrival_date": "ETA",
        "status": "in_transit | delivered",
    },
    TableName.SALES_HISTORY: {
        "date": "Sales date",
        "item_id": "SKU",
        "location_id": "Store",
        "units": "Units sold",
    },
    TableName.FORECAST: {
        "date": "Forecast date",
        "item_id": "SKU",
        "location_id": "Store",
        "forecast_units": "Forecast units",
    },
    TableName.SAFETY_STOCK: {
        "item_id": "SKU",
        "location_id": "Store or DC",
        "service_level": "Target cycle service level (0-1)",
        "safety_stock_units": "Configured safety stock",
        "lead_time_days": "Replenishment lead time into this location",
        "lead_time_std_days": "Std deviation of lead time",
    },
}

#: Date column used for range filtering, per table.
DATE_COLUMNS: dict[TableName, str] = {
    TableName.INVENTORY_SNAPSHOT: "snapshot_date",
    TableName.SALES_HISTORY: "date",
    TableName.FORECAST: "date",
    TableName.IN_TRANSIT: "expected_arrival_date",
    TableName.SAFETY_STOCK: "date",  # only when safety stock is time-phased (see OPTIONAL_COLUMNS)
}

#: Columns a table may have. safety_stock.date makes safety stock time-phased: one row per
#: item-location per day (for example 52 weeks ahead from the planning day). Without it, one row
#: per item-location applies to every day.
OPTIONAL_COLUMNS: dict[TableName, dict[str, str]] = {
    TableName.SAFETY_STOCK: {"date": "Day this safety stock applies to (time-phased safety stock)"},
}

# id columns are always strings (BigQuery STRING), even when they hold only digits
ID_COLUMNS = ("item_id", "location_id", "origin_id", "destination_id", "parent_dc_id", "shipment_id")

Filters = dict[str, Iterable[Any]]


class DataSource(ABC):
    """Base class for every data backend."""

    name: str = "base"

    @abstractmethod
    def fetch(
        self,
        table: TableName | str,
        filters: Filters | None = None,
        date_from: date | None = None,
        date_to: date | None = None,
    ) -> pd.DataFrame:
        """Return rows of ``table`` where every ``filters[col]`` matches one of its values
        and the table's date column (see :data:`DATE_COLUMNS`) is within ``[date_from, date_to]``."""

    @abstractmethod
    def as_of_date(self) -> date:
        """Business date the data represents (latest snapshot date)."""

    def health(self) -> dict[str, Any]:
        return {"source": self.name, "as_of": self.as_of_date().isoformat()}

    # convenience -----------------------------------------------------------
    @staticmethod
    def normalise(table: TableName | str, df: pd.DataFrame) -> pd.DataFrame:
        """Coerce date columns to ``datetime64`` and ids to ``str`` so all sources look alike."""
        table = TableName(table)
        for col in ("snapshot_date", "date", "ship_date", "expected_arrival_date"):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col])
        for col in ID_COLUMNS:
            if col in df.columns:
                df[col] = df[col].astype("string").astype(object).where(df[col].notna(), None)
        missing = set(SCHEMA[table]) - set(df.columns)
        if missing:
            raise ValueError(f"{table.value}: data source is missing columns {sorted(missing)}")
        return df
