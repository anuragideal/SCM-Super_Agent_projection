"""Abstract data source.

A data source only knows how to *fetch filtered rows* of the seven logical tables below.
All supply chain logic (aggregation to item / item-store / item-DC, days of supply,
forecast accuracy ...) lives in :class:`scm_agents.data.views.SupplyChainViews`, so a new
backend (Snowflake, Postgres, an API) only has to implement :meth:`DataSource.fetch`.
"""

from __future__ import annotations

import re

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
    REPL_PLAN_ORDER = "repl_plan_order"
    REPL_PLAN_PROJECTION = "repl_plan_projection"
    VALIDITY_ITEMS = "validity_items"
    ITEM_VALIDITY = "item_validity"


#: Tables a source may leave out. Without them the replenishment plan / validity checks are skipped and
#: everything else works as before.
OPTIONAL_TABLES: frozenset[TableName] = frozenset({TableName.REPL_PLAN_ORDER, TableName.REPL_PLAN_PROJECTION,
                                                   TableName.VALIDITY_ITEMS, TableName.ITEM_VALIDITY})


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
    TableName.REPL_PLAN_ORDER: {
        "plan_order_id": "Replenishment plan order id",
        "item_id": "SKU (WMT item; store rows may also use the repl group)",
        "location_id": "Receiving store or DC",
        "order_date": "Day the plan will release (place) the order",
        "arrival_date": "Day the plan expects the order to arrive (need / receipt date)",
        "qty": "Planned units",
    },
    TableName.REPL_PLAN_PROJECTION: {
        "date": "Projection day",
        "item_id": "SKU (WMT item; store rows may also use the repl group)",
        "location_id": "Store or DC",
        "projected_on_hand": "End-of-day stock the replenishment plan projects for that day",
    },
    TableName.VALIDITY_ITEMS: {
        "item_id": "Item to watch for validity drops (WMT item or repl group). Start file, mostly static",
    },
    TableName.ITEM_VALIDITY: {
        "date": "Day of this status",
        "item_id": "SKU (WMT item; store rows may also use the repl group)",
        "is_valid": "Is the item valid (may be ordered) that day: Y/N, 1/0, true/false, valid/invalid ...",
    },
}

#: Date column used for range filtering, per table.
DATE_COLUMNS: dict[TableName, str] = {
    TableName.INVENTORY_SNAPSHOT: "snapshot_date",
    TableName.SALES_HISTORY: "date",
    TableName.FORECAST: "date",
    TableName.IN_TRANSIT: "expected_arrival_date",
    TableName.SAFETY_STOCK: "date",  # only when safety stock is time-phased (see OPTIONAL_COLUMNS)
    TableName.REPL_PLAN_ORDER: "arrival_date",
    TableName.REPL_PLAN_PROJECTION: "date",
    TableName.ITEM_VALIDITY: "date",
}

#: Columns a table may have. safety_stock.date makes safety stock time-phased: one row per
#: item-location per day (for example 52 weeks ahead from the planning day). Without it, one row
#: per item-location applies to every day.
OPTIONAL_COLUMNS: dict[TableName, dict[str, str]] = {
    TableName.SAFETY_STOCK: {"date": "Day this safety stock applies to (time-phased safety stock)"},
    TableName.ITEMS: {
        "chamber": "Storage chamber the item is kept in (e.g. Ambient, Chilled, Frozen)",
        "department": "Department number the item belongs to (read as text, like the ids)",
        "repl_group_id": "Replenishment group the WMT item rolls up to. Several WMT items (e.g. from different "
                         "vendors) share one repl group; store stock, sales and forecast are judged per group",
        "vendor_id": "Vendor that supplies this WMT item (shown only)",
    },
    TableName.IN_TRANSIT: {
        "origin_id": "Shipping DC or vendor. When absent or blank it is read from locations.parent_dc_id "
                     "of the destination (blank for shipments into a DC, i.e. from a vendor)",
    },
    TableName.REPL_PLAN_ORDER: {
        "source_id": "Shipping DC or vendor (shown only)",
        "status": "planned | firm | released | cancelled (cancelled rows are ignored)",
    },
    TableName.REPL_PLAN_PROJECTION: {
        "planned_receipts": "Units the plan expects to receive that day (shown only)",
        "planned_demand": "Demand the plan used for that day (shown only)",
    },
    TableName.ITEM_VALIDITY: {
        "location_id": "Store or DC the status applies to. Absent or blank = every location",
        "sourcing_active": "Is the sourcing active that day (same values as is_valid). Absent = validity alone decides",
        "source_id": "Vendor or DC of this row. Several rows per day: one working source is enough",
    },
    TableName.LOCATIONS: {
        "location_name": "Display name of the store or DC",
        "latitude": "Latitude in decimal degrees (for the map)",
        "longitude": "Longitude in decimal degrees (for the map, negative in the US)",
    },
}

# id columns are always strings (BigQuery STRING), even when they hold only digits
ID_COLUMNS = ("item_id", "location_id", "origin_id", "destination_id", "parent_dc_id", "shipment_id", "department",
              "repl_group_id", "vendor_id", "plan_order_id", "source_id")

Filters = dict[str, Iterable[Any]]


_SLASHED = re.compile(r"^\s*(\d{1,2})[/.-](\d{1,2})[/.-](\d{2}|\d{4})\s*$")


def parse_dates(values: pd.Series, where: str = "date") -> pd.Series:
    """Read a date column the same way for every row.

    Accepts ISO dates (2026-12-17, also with a time) and the day/month/year layouts Excel writes
    when a CSV is saved with regional settings (17/12/26, 17/12/2026, 17-12-2026). For slashed dates
    the order is decided once for the whole column: day first unless some value only makes sense as
    month first (e.g. 12/17/26). Ambiguous columns (every value could be either) are read day first,
    the common Excel layout outside the US. Blank cells stay empty; anything else unreadable raises an
    error that names the file, column and value.
    """
    if pd.api.types.is_datetime64_any_dtype(values):
        return values
    text = values.astype("string").str.strip().replace("", pd.NA)
    present = text.dropna()
    if present.empty:
        return pd.to_datetime(text, errors="coerce")
    try:
        return pd.to_datetime(text, format="ISO8601")
    except (ValueError, TypeError):
        pass
    parts = present.str.extract(_SLASHED)
    bad = present[parts[0].isna()]
    if not bad.empty:
        raise ValueError(f"{where}: can't read {bad.iloc[0]!r} as a date. Use YYYY-MM-DD (e.g. 2026-12-17) "
                         "or day/month/year (17/12/2026).")
    first, second = parts[0].astype(int), parts[1].astype(int)
    day_first = not (second > 12).any()          # a 'day' above 12 in the second place means month first
    if not day_first and (first > 12).any():
        a, b = present[first > 12].iloc[0], present[second > 12].iloc[0]
        raise ValueError(f"{where}: mixes day/month and month/day order ({a!r} and {b!r}). "
                         "Save the dates as YYYY-MM-DD.")
    year = parts[2].where(parts[2].str.len() == 4, "20" + parts[2])
    day, month = (first, second) if day_first else (second, first)
    iso = year + "-" + month.astype(str).str.zfill(2) + "-" + day.astype(str).str.zfill(2)
    out = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    parsed = pd.to_datetime(iso, format="%Y-%m-%d", errors="coerce")
    if parsed.isna().any():
        raise ValueError(f"{where}: {present[parsed.isna()].iloc[0]!r} is not a real date.")
    out.loc[present.index] = parsed.to_numpy()
    return out


#: Words accepted in a yes/no status column (case and surrounding spaces don't matter).
_YES = {"1", "1.0", "y", "yes", "true", "t", "valid", "active", "a"}
_NO = {"0", "0.0", "n", "no", "false", "f", "invalid", "inactive", "lost", "i"}


def parse_flags(values: pd.Series, where: str = "flag") -> pd.Series:
    """Read a yes/no column as 1.0 / 0.0 (blank stays empty). Anything else raises an error naming the value."""
    text = values.astype("string").str.strip().str.lower().replace("", pd.NA)
    out = text.map({**{w: 1.0 for w in _YES}, **{w: 0.0 for w in _NO}}).astype(float)
    bad = values[text.notna() & out.isna()]
    if not bad.empty:
        raise ValueError(f"{where}: can't read {bad.iloc[0]!r} as yes or no. Use Y/N, 1/0, true/false, "
                         "valid/invalid or active/inactive.")
    return out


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

    @staticmethod
    def fill_origin(in_transit: pd.DataFrame, locations: pd.DataFrame) -> pd.DataFrame:
        """Shipment source: use ``origin_id`` when the file has it, otherwise the destination's serving DC
        from the location file (stores are supplied by their parent DC; DCs by a vendor, left blank)."""
        parent = dict(zip(locations.location_id, locations.parent_dc_id))
        derived = in_transit.destination_id.map(parent)
        if "origin_id" in in_transit.columns:
            given = in_transit.origin_id.where(in_transit.origin_id.astype("string").str.strip() != "")
            in_transit["origin_id"] = given.fillna(derived)
        else:
            in_transit["origin_id"] = derived
        in_transit["origin_id"] = in_transit.origin_id.astype(object).where(in_transit.origin_id.notna(), None)
        return in_transit

    def has_table(self, table: TableName | str) -> bool:
        """False when an optional table (see :data:`OPTIONAL_TABLES`) is not provided by this source."""
        return True

    @staticmethod
    def empty_table(table: TableName | str) -> pd.DataFrame:
        """A table with its schema columns and no rows (for an optional table that is not provided)."""
        table = TableName(table)
        df = pd.DataFrame({c: pd.Series(dtype=object) for c in SCHEMA[table]})
        return DataSource.normalise(table, df)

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
        for col in ("snapshot_date", "date", "ship_date", "expected_arrival_date", "order_date", "arrival_date"):
            if col in df.columns:
                df[col] = parse_dates(df[col], f"{table.value}.{col}")
        if table == TableName.ITEM_VALIDITY:
            for col in ("is_valid", "sourcing_active"):
                if col in df.columns:
                    df[col] = parse_flags(df[col], f"{table.value}.{col}")
        for col in ID_COLUMNS:
            if col in df.columns:
                df[col] = df[col].astype("string").astype(object).where(df[col].notna(), None)
        missing = set(SCHEMA[table]) - set(df.columns)
        if missing:
            raise ValueError(f"{table.value}: missing column(s) {sorted(missing)}. Found {list(df.columns)}. "
                             f"Expected {list(SCHEMA[table])} (names are case-sensitive).")
        return df
