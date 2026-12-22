"""Analytic views built on top of any :class:`DataSource`.

Every view returns one row per *grain*:

* ``item``        - item across the whole network (stores + DCs summed)
* ``item_store``  - item x store
* ``item_dc``     - item x DC (DC demand = sum of the stores it serves)

Item cross-reference: when the item file has ``repl_group_id``, one repl group holds several WMT
items (e.g. premium, organic and regular bananas from different vendors). Sales are recorded per WMT
item at the store, but store stock, forecast, safety stock and "out of stock" are judged per repl
group, so store rows are re-keyed to the repl group and added up. DC rows stay per WMT item because
DC -> store planning and order constraints work per WMT item. The network grain is per repl group.
Store-side tables may hold either the repl group number or the WMT item numbers in ``item_id``.

The same code runs against synthetic CSVs and BigQuery because sources only return raw rows.
"""

from __future__ import annotations

from datetime import date, timedelta
from statistics import NormalDist
from typing import Iterable

import numpy as np
import pandas as pd

from scm_agents.config import MetricsConfig
from scm_agents.core.models import Level
from scm_agents.data.base import DataSource, TableName
from scm_agents.data.validity import ValidityTracker


def _lst(values: Iterable[str] | None) -> list[str] | None:
    return list(values) if values else None


#: How rows of a store-side table are added up when WMT items are re-keyed to their repl group:
#: (extra key columns besides item_id + location, column -> aggregation).
_ROLLUP: dict[TableName, tuple[list[str], dict[str, str]]] = {
    TableName.INVENTORY_SNAPSHOT: (["snapshot_date"], {"on_hand": "sum", "allocated": "sum", "on_order": "sum"}),
    TableName.SALES_HISTORY: (["date"], {"units": "sum"}),
    TableName.FORECAST: (["date"], {"forecast_units": "sum"}),
    TableName.SAFETY_STOCK: (["date"], {"safety_stock_units": "sum", "service_level": "mean",
                                        "lead_time_days": "max", "lead_time_std_days": "max"}),
    TableName.REPL_PLAN_PROJECTION: (["date"], {"projected_on_hand": "sum"}),
}


def _walk(stock: np.ndarray, rec: np.ndarray, dem: np.ndarray, ss: np.ndarray) -> dict[str, np.ndarray]:
    """Walk stock forward one day at a time: add that day's receipts, take that day's demand.

    Returns the first stockout day (1-based, NaN if none), units short over the horizon, the first day
    below safety stock and the lowest stock reached."""
    n, horizon = dem.shape
    stockout_day = np.full(n, np.nan)
    below_ss_day = np.full(n, np.nan)
    short = np.zeros(n)
    min_stock = stock.copy()
    for d in range(horizon):
        stock = stock + rec[:, d]
        unmet = np.clip(dem[:, d] - stock, 0, None)
        newly_out = (unmet > 0.5) & np.isnan(stockout_day)
        stockout_day[newly_out] = d + 1
        short += unmet
        stock = np.clip(stock - dem[:, d], 0, None)
        below_ss_day[(stock < ss[:, d]) & np.isnan(below_ss_day)] = d + 1
        min_stock = np.minimum(min_stock, stock)
    return {"stockout_day": stockout_day, "short": short, "below_ss_day": below_ss_day, "min_stock": min_stock}


def _first_day(mask: np.ndarray) -> np.ndarray:
    """1-based index of the first True per row, NaN when none."""
    hit = mask.any(axis=1)
    return np.where(hit, mask.argmax(axis=1) + 1, np.nan)


class SupplyChainViews:
    def __init__(self, source: DataSource, metrics: MetricsConfig | None = None):
        self.source = source
        self.m = metrics or MetricsConfig()
        self._locations: pd.DataFrame | None = None
        self._groups: dict[str, str] | None = None
        self.validity = ValidityTracker(self)

    # ------------------------------------------------------------------ helpers
    @property
    def as_of(self) -> date:
        return self.source.as_of_date()

    def locations(self) -> pd.DataFrame:
        if self._locations is None:
            self._locations = self.source.fetch(TableName.LOCATIONS)
        return self._locations

    # ------------------------------------------------------------------ item cross-reference
    def item_groups(self) -> dict[str, str]:
        """WMT item -> repl group from ``items.repl_group_id``. Empty when the column is absent or
        ``metrics.store_item_grain`` is ``item``; then every item is judged on its own as before."""
        if self._groups is None:
            groups: dict[str, str] = {}
            if self.m.store_item_grain == "repl_group":
                items = self.source.fetch(TableName.ITEMS)
                if "repl_group_id" in items.columns:
                    rg = items.repl_group_id.astype("string").str.strip()
                    ok = (rg.notna() & (rg != "")).to_numpy(dtype=bool)
                    groups = dict(zip(items.item_id[ok].astype(str), rg[ok].astype(str)))
            self._groups = groups
        return self._groups

    @property
    def grouped(self) -> bool:
        return bool(self.item_groups())

    def group_members(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for item, grp in self.item_groups().items():
            out.setdefault(grp, []).append(item)
        return out

    def to_group(self, ids: pd.Series) -> pd.Series:
        """Repl group of each id (a WMT item); any other id (a repl group, an ungrouped item) is kept."""
        g = self.item_groups()
        return ids.map(lambda i: g.get(i, i)).astype(object)

    def _related_ids(self, item_ids: list[str] | None) -> list[str] | None:
        """Ids to fetch to answer for ``item_ids``: the ids, their repl groups and every WMT item of those groups."""
        if not item_ids or not self.grouped:
            return item_ids
        g, members = self.item_groups(), self.group_members()
        groups = {g.get(i, i) for i in item_ids}
        out = set(item_ids) | groups
        for grp in groups:
            out |= set(members.get(grp, []))
        return sorted(out)

    def _keep_requested(self, df: pd.DataFrame, item_ids: list[str] | None, wmt_rows: bool) -> pd.DataFrame:
        """Drop rows fetched only as context. ``wmt_rows``: the rows are WMT items (DC grain), so a requested
        repl group means its WMT items; otherwise rows are repl groups, so a requested WMT item means its group."""
        if not item_ids or not self.grouped or df.empty:
            return df
        g, members = self.item_groups(), self.group_members()
        req = set(item_ids)
        keep = req | ({m for i in req for m in members.get(i, [])} if wmt_rows else {g.get(i, i) for i in req})
        return df[df.item_id.isin(keep)]

    def _roll(self, df: pd.DataFrame, table: TableName, everywhere: bool = False,
              loc_col: str = "location_id") -> pd.DataFrame:
        """Re-key store rows (all rows when ``everywhere``) from WMT item to repl group and add them up."""
        if not self.grouped or df.empty:
            return df
        rows = pd.Series(True, index=df.index) if everywhere else df[loc_col].isin(set(self._store_to_dc()))
        rekey = rows & df.item_id.isin(set(self.item_groups()))
        if not rekey.any():
            return df
        moved = df[rekey].copy()
        moved["item_id"] = self.to_group(moved.item_id)
        if table in _ROLLUP:
            extra, agg = _ROLLUP[table]
            keys = [c for c in extra if c in moved.columns] + ["item_id", loc_col]
            agg = {c: f for c, f in agg.items() if c in moved.columns}
            agg.update({c: "first" for c in moved.columns if c not in keys and c not in agg})
            moved = moved.groupby(keys, dropna=False, sort=False).agg(agg).reset_index()[list(df.columns)]
        return pd.concat([df[~rekey], moved], ignore_index=True)

    def _annotate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add ``repl_group_id`` and ``item_grain`` (wmt_item | repl_group) when the cross-reference is in use."""
        if not self.grouped or "item_id" not in df.columns:
            return df
        g, members = self.item_groups(), self.group_members()
        df = df.copy()
        df["repl_group_id"] = df.item_id.map(lambda i: g.get(i) or (i if i in members else None))
        df["item_grain"] = df.item_id.map(lambda i: "wmt_item" if i in g else ("repl_group" if i in members else "item"))
        df["wmt_items_in_group"] = df.repl_group_id.map(lambda r: len(members.get(r, [])) if r else None)
        return df

    def item_sales_shares(self, item_ids: list[str] | None, dc_ids: list[str]) -> pd.DataFrame:
        """Each WMT item's share of its repl group's actual store sales, per DC.

        Returns one row per (repl group, DC, WMT item) with ``share`` (0-1) and ``share_basis``:

        * ``dc_stores`` - units sold of the WMT item at the stores the DC serves, divided by units sold of
          the whole repl group at those stores, over the last ``metrics.dc_split_lookback_days`` days. A WMT
          item that sold nothing there gets 0.
        * ``network``   - the group sold nothing at this DC's stores: the same share over all stores.
        * ``equal``     - the group sold nothing anywhere (or ``dc_forecast_split: equal``): 1 / WMT items.
        """
        members = self.group_members()
        if item_ids:
            groups = set(self.to_group(pd.Series(list(item_ids), dtype=object)))
            members = {k: v for k, v in members.items() if k in groups}
        grid = pd.DataFrame([(grp, dc, it) for grp, its in members.items() for dc in dc_ids for it in its],
                            columns=["repl_group_id", "location_id", "item_id"])
        n_items = grid.repl_group_id.map(lambda grp: len(members[grp]))
        grid["share"], grid["share_basis"] = 1 / n_items, "equal"
        if self.m.dc_forecast_split == "equal" or grid.empty:
            return grid
        sales = self.source.fetch(TableName.SALES_HISTORY, {"item_id": [i for v in members.values() for i in v]},
                                  date_from=self.as_of - timedelta(days=self.m.dc_split_lookback_days - 1),
                                  date_to=self.as_of)
        sales = sales.assign(location_id=sales.location_id.map(self._store_to_dc()).astype(object))
        sales = sales[sales.location_id.notna()]
        sales["repl_group_id"] = self.to_group(sales.item_id)

        def shares(keys: list[str]) -> pd.Series:
            units = sales.groupby([*keys, "item_id"]).units.sum()
            total = units.groupby(level=keys).transform("sum")
            return (units / total.where(total > 0)).dropna()

        at_dc = shares(["repl_group_id", "location_id"])
        network = shares(["repl_group_id"])
        group_sold_at_dc = set(at_dc.index.droplevel("item_id"))
        group_sold = set(network.index.get_level_values("repl_group_id"))
        for i, r in grid.iterrows():
            if (r.repl_group_id, r.location_id) in group_sold_at_dc:
                grid.at[i, "share"] = float(at_dc.get((r.repl_group_id, r.location_id, r.item_id), 0.0))
                grid.at[i, "share_basis"] = "dc_stores"
            elif r.repl_group_id in group_sold:
                grid.at[i, "share"] = float(network.get((r.repl_group_id, r.item_id), 0.0))
                grid.at[i, "share_basis"] = "network"
        return grid

    def _split_group_forecast(self, fc: pd.DataFrame, item_ids, dc_ids) -> tuple[pd.DataFrame, pd.DataFrame]:
        """DC forecast rows keyed by repl group -> one row per WMT item: group forecast x the item's share of
        the group's actual sales (see :meth:`item_sales_shares`). Returns (forecast, shares used)."""
        g, members = self.item_groups(), self.group_members()
        shares = self.item_sales_shares(item_ids, dc_ids)
        is_group = (fc.item_id.isin(set(members)) & ~fc.item_id.isin(set(g))).to_numpy(dtype=bool)
        if not is_group.any():
            return fc, shares
        grp = fc[is_group].rename(columns={"item_id": "repl_group_id"})
        split = grp.merge(shares[["repl_group_id", "location_id", "item_id", "share"]],
                          on=["repl_group_id", "location_id"], how="inner")
        split["forecast_units"] = split.forecast_units * split.share
        return pd.concat([fc[~is_group], split[list(fc.columns)]], ignore_index=True), shares

    def _scope(self, level: Level, location_ids: list[str] | None) -> tuple[list[str], list[str]]:
        """Return (target locations at this grain, store locations needed for demand)."""
        loc = self.locations()
        stores = loc[loc.location_type == "store"]
        if level == Level.ITEM_STORE:
            # a DC id at store level means "the stores served by that DC"
            target = stores if not location_ids else stores[
                stores.location_id.isin(location_ids) | stores.parent_dc_id.isin(location_ids)]
            return target.location_id.tolist(), target.location_id.tolist()
        if level == Level.ITEM_DC:
            dcs = loc[loc.location_type == "dc"]
            target = dcs if not location_ids else dcs[dcs.location_id.isin(location_ids)]
            child = stores[stores.parent_dc_id.isin(target.location_id)]
            return target.location_id.tolist(), child.location_id.tolist()
        # item level: the whole network
        return loc.location_id.tolist(), stores.location_id.tolist()

    def safety_stock(self, filters, horizon_days: int = 0,
                     roll: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        """Safety stock in effect today, plus (for time-phased data) the value for each future day.

        Returns ``(today, daily)``. ``today`` has one row per item-location. When the table has a
        ``date`` column (one row per item-location per day), today's row is the latest one on or
        before the as-of date (or the first one after it if the plan starts later), and ``daily`` is
        indexed by (item_id, location_id) with columns 1..horizon_days holding that day's safety
        stock (carried forward over missing days). Without a ``date`` column ``daily`` is None and
        the single row applies to every day. ``roll`` ("stores" or "all") re-keys WMT items to their
        repl group first (see :meth:`_roll`).
        """
        keys = ["item_id", "location_id"]
        as_of = pd.Timestamp(self.as_of)
        ss = self.source.fetch(TableName.SAFETY_STOCK, filters,
                               date_from=self.as_of - timedelta(days=self.m.safety_stock_lookback_days),
                               date_to=self.as_of + timedelta(days=max(horizon_days, 0)))
        if roll:
            ss = self._roll(ss, TableName.SAFETY_STOCK, everywhere=roll == "all")
        if "date" not in ss.columns or ss["date"].isna().all():
            return ss.drop(columns=["date"], errors="ignore"), None
        ss = ss.dropna(subset=["date"]).sort_values("date")
        current = ss[ss.date <= as_of].groupby(keys).tail(1)
        later = ss[ss.date > as_of].groupby(keys).head(1)
        later = later[~later.set_index(keys).index.isin(current.set_index(keys).index)]
        today = pd.concat([current, later]).drop(columns=["date"]).reset_index(drop=True)
        if horizon_days <= 0:
            return today, None
        ss["day"] = (ss.date - as_of).dt.days
        grid = ss.pivot_table(index=keys, columns="day", values="safety_stock_units", aggfunc="last")
        days = range(int(min(grid.columns.min(), 0)), horizon_days + 1)
        daily = grid.reindex(columns=days).ffill(axis=1).bfill(axis=1)
        return today, daily.loc[:, list(range(1, horizon_days + 1))]

    def _store_to_dc(self) -> dict[str, str]:
        loc = self.locations()
        st = loc[loc.location_type == "store"]
        return dict(zip(st.location_id, st.parent_dc_id))

    def _demand_stats(self, item_ids, store_ids, days: int, roll: bool = False) -> pd.DataFrame:
        """Average / std daily demand per item x store over the last ``days`` days, plus last sale date."""
        as_of = self.as_of
        sales = self.source.fetch(
            TableName.SALES_HISTORY,
            {"item_id": item_ids, "location_id": store_ids},
            date_from=as_of - timedelta(days=max(days, 90)),
            date_to=as_of,
        )
        if roll:  # store demand per repl group
            sales = self._roll(sales, TableName.SALES_HISTORY)
        if sales.empty:
            return pd.DataFrame(columns=["item_id", "location_id", "avg_daily_demand", "std_daily_demand",
                                         "hist_avg_daily_demand", "last_sale_date"])
        recent_from = pd.Timestamp(as_of - timedelta(days=days))
        recent = sales[sales.date >= recent_from]
        g = recent.groupby(["item_id", "location_id"]).units
        out = pd.DataFrame({
            "avg_daily_demand": g.sum() / days,
            "std_daily_demand": g.std(ddof=0),
        })
        older = sales[sales.date < recent_from].groupby(["item_id", "location_id"]).units
        span = max(1, (recent_from - sales.date.min()).days)
        out["hist_avg_daily_demand"] = older.sum() / span
        out["last_sale_date"] = sales[sales.units > 0].groupby(["item_id", "location_id"]).date.max()
        return out.reset_index()

    # ------------------------------------------------------------------ inventory
    def inventory_position(
        self, level: Level, item_ids: Iterable[str] | None = None, location_ids: Iterable[str] | None = None
    ) -> pd.DataFrame:
        """On-hand, in-transit (incl. overdue), demand and days of supply at the requested grain."""
        level = Level(level)
        item_ids, location_ids = _lst(item_ids), _lst(location_ids)
        targets, stores = self._scope(level, location_ids)
        as_of = self.as_of
        loc_type = self.locations().set_index("location_id").location_type
        requested, item_ids = item_ids, self._related_ids(item_ids)
        everywhere = level == Level.ITEM  # network rows are per repl group, DCs included

        snap = self.source.fetch(TableName.INVENTORY_SNAPSHOT, {"item_id": item_ids, "location_id": targets + stores},
                                 date_from=as_of, date_to=as_of)
        snap = self._roll(snap, TableName.INVENTORY_SNAPSHOT, everywhere)
        transit = self.source.fetch(TableName.IN_TRANSIT, {"item_id": item_ids, "destination_id": targets + stores})
        transit = self._roll(transit, TableName.IN_TRANSIT, everywhere, loc_col="destination_id")
        transit = transit[transit.status == "in_transit"].copy()
        grace = pd.Timestamp(as_of - timedelta(days=self.m.overdue_grace_days))
        transit["days_overdue"] = (pd.Timestamp(as_of) - transit.expected_arrival_date).dt.days.clip(lower=0)
        transit["overdue"] = transit.expected_arrival_date < grace
        tr = transit.groupby(["item_id", "destination_id"]).agg(
            in_transit_qty=("qty", "sum"),
            overdue_in_transit_qty=("qty", lambda s: s[transit.loc[s.index, "overdue"]].sum()),
            max_days_overdue=("days_overdue", "max"),
            open_shipments=("shipment_id", "count"),
        ).reset_index().rename(columns={"destination_id": "location_id"})

        ss, _ = self.safety_stock({"item_id": item_ids, "location_id": targets + stores},
                                  roll="all" if everywhere else "stores")
        demand = self._demand_stats(item_ids, stores, self.m.demand_lookback_days, roll=True)

        base = snap[["item_id", "location_id", "on_hand", "allocated", "on_order"]]
        base = base.merge(tr, on=["item_id", "location_id"], how="left")
        base = base.merge(ss[["item_id", "location_id", "safety_stock_units", "lead_time_days"]],
                          on=["item_id", "location_id"], how="left")
        for c in ("in_transit_qty", "overdue_in_transit_qty", "max_days_overdue", "open_shipments"):
            base[c] = base[c].fillna(0)
        base["location_type"] = base.location_id.map(loc_type)

        store_rows = base[base.location_type == "store"].merge(demand, on=["item_id", "location_id"], how="left")
        # an item-store with no sales in the window has no last sale date; keep the column a date type
        last_sale = pd.to_datetime(store_rows.last_sale_date)
        store_rows["days_since_last_sale"] = (pd.Timestamp(as_of) - last_sale).dt.days
        store_rows["below_ss"] = (store_rows.on_hand + store_rows.in_transit_qty) < store_rows.safety_stock_units

        if level == Level.ITEM_STORE:
            out = store_rows[store_rows.location_id.isin(targets)].drop(columns=["last_sale_date"])
        elif level == Level.ITEM_DC and self.grouped:
            out = self._dc_rows_grouped(base[base.location_id.isin(targets)], store_rows, item_ids, stores)
        elif level == Level.ITEM_DC:
            s2d = self._store_to_dc()
            store_rows["dc_id"] = store_rows.location_id.map(s2d)
            child = store_rows.groupby(["item_id", "dc_id"]).agg(
                avg_daily_demand=("avg_daily_demand", "sum"),
                hist_avg_daily_demand=("hist_avg_daily_demand", "sum"),
                child_stores=("location_id", "count"),
                child_stores_below_ss=("below_ss", "sum"),
                child_store_on_hand=("on_hand", "sum"),
            ).reset_index().rename(columns={"dc_id": "location_id"})
            child["share_stores_below_ss"] = child.child_stores_below_ss / child.child_stores
            out = base[base.location_id.isin(targets)].merge(child, on=["item_id", "location_id"], how="left")
        else:
            net_demand = store_rows.groupby("item_id").agg(
                avg_daily_demand=("avg_daily_demand", "sum"),
                hist_avg_daily_demand=("hist_avg_daily_demand", "sum"),
                stores_below_ss=("below_ss", "sum"),
                stores=("location_id", "count"),
            )
            sums = base.groupby("item_id")[["on_hand", "allocated", "on_order", "in_transit_qty",
                                            "overdue_in_transit_qty", "open_shipments", "safety_stock_units"]].sum()
            sums["max_days_overdue"] = base.groupby("item_id").max_days_overdue.max()
            sums["lead_time_days"] = base[base.location_type == "dc"].groupby("item_id").lead_time_days.max()
            out = sums.join(net_demand).reset_index()
            out["location_id"] = None
            out["location_type"] = "network"

        out = out.copy()
        demand_safe = out.avg_daily_demand.where(out.avg_daily_demand > 0)
        out["days_of_supply"] = (out.on_hand.clip(lower=0) / demand_safe).round(1)
        out["days_of_supply_incl_transit"] = ((out.on_hand.clip(lower=0) + out.in_transit_qty) / demand_safe).round(1)
        out["level"] = level.value
        out = self._keep_requested(out, requested, wmt_rows=level == Level.ITEM_DC)
        return self._annotate(out).reset_index(drop=True).round(3)

    def _dc_rows_grouped(self, dc_rows: pd.DataFrame, store_rows: pd.DataFrame, item_ids, stores) -> pd.DataFrame:
        """DC rows (per WMT item) when stores are judged per repl group.

        Demand of a WMT item at a DC = its own sales at the stores that DC serves (sales are recorded per
        WMT item). The store-side figures (stores below safety stock, store stock) are per repl group, so
        a DC row shows those of its item's repl group."""
        s2d = self._store_to_dc()
        raw = self._demand_stats(item_ids, stores, self.m.demand_lookback_days, roll=False)
        raw["location_id"] = raw.location_id.map(s2d).astype(object)
        dem = raw.groupby(["item_id", "location_id"]).agg(
            avg_daily_demand=("avg_daily_demand", "sum"),
            hist_avg_daily_demand=("hist_avg_daily_demand", "sum")).reset_index()
        store_rows = store_rows.assign(location_id=store_rows.location_id.map(s2d).astype(object))
        child = store_rows.groupby(["item_id", "location_id"]).agg(
            child_stores=("below_ss", "count"),
            child_stores_below_ss=("below_ss", "sum"),
            child_store_on_hand=("on_hand", "sum"),
        ).reset_index().rename(columns={"item_id": "_group"})
        child["share_stores_below_ss"] = child.child_stores_below_ss / child.child_stores
        out = dc_rows.assign(_group=self.to_group(dc_rows.item_id))
        out = out.merge(dem, on=["item_id", "location_id"], how="left")
        out = out.merge(child, on=["_group", "location_id"], how="left").drop(columns=["_group"])
        return out

    def in_transit_detail(
        self, item_ids: Iterable[str] | None = None, location_ids: Iterable[str] | None = None, overdue_only: bool = False
    ) -> pd.DataFrame:
        as_of = self.as_of
        df = self.source.fetch(TableName.IN_TRANSIT, {"item_id": _lst(item_ids), "destination_id": _lst(location_ids)})
        df = df[df.status == "in_transit"].copy()
        df["days_overdue"] = (pd.Timestamp(as_of) - df.expected_arrival_date).dt.days.clip(lower=0)
        if overdue_only:
            df = df[df.days_overdue > self.m.overdue_grace_days]
        return self._annotate(df.sort_values("days_overdue", ascending=False).reset_index(drop=True))

    # ------------------------------------------------------------------ safety stock
    def safety_stock_position(
        self, level: Level, item_ids: Iterable[str] | None = None, location_ids: Iterable[str] | None = None,
        default_service_level: float = 0.95,
    ) -> pd.DataFrame:
        """Configured vs statistically recommended safety stock and current coverage.

        recommended = z(service level) * sqrt(LT * sigma_d^2 + d^2 * sigma_LT^2)
        """
        level = Level(level)
        inv = self.inventory_position(level, item_ids, location_ids)
        requested = _lst(item_ids)
        item_ids = self._related_ids(requested)
        targets, stores = self._scope(level, _lst(location_ids))
        ss, _ = self.safety_stock({"item_id": item_ids, "location_id": targets + stores},
                                  roll="all" if level == Level.ITEM else "stores")

        lookback = max(self.m.demand_lookback_days, 56)
        sales = self.source.fetch(TableName.SALES_HISTORY, {"item_id": item_ids, "location_id": stores},
                                  date_from=self.as_of - timedelta(days=lookback), date_to=self.as_of)
        if level != Level.ITEM_DC:  # store / network demand per repl group; DC demand stays per WMT item
            sales = self._roll(sales, TableName.SALES_HISTORY)
        if level == Level.ITEM_DC:
            sales["location_id"] = sales.location_id.map(self._store_to_dc()).astype(object)
        elif level == Level.ITEM:
            sales["location_id"] = "ALL"
        daily = sales.groupby(["item_id", "location_id", "date"], dropna=False).units.sum().reset_index()
        stats = daily.groupby(["item_id", "location_id"], dropna=False).units.agg(
            mean_daily_demand="mean", std_daily_demand="std").reset_index()
        stats = stats.astype({"item_id": object, "location_id": object,
                              "mean_daily_demand": float, "std_daily_demand": float})

        if level == Level.ITEM:
            pol = ss.groupby("item_id").agg(
                safety_stock_units=("safety_stock_units", "sum"),
                service_level=("service_level", "mean"),
                lead_time_days=("lead_time_days", "mean"),
                lead_time_std_days=("lead_time_std_days", "mean"),
            ).reset_index()
            pol["location_id"] = "ALL"
            inv["location_id"] = "ALL"
        else:
            pol = ss[ss.location_id.isin(targets)].astype({"location_id": object})

        out = pol.merge(stats, on=["item_id", "location_id"], how="left")
        out["service_level"] = out.service_level.fillna(default_service_level)
        z = out.service_level.clip(0.5, 0.9999).map(NormalDist().inv_cdf)
        out["recommended_safety_stock"] = (z * np.sqrt(
            out.lead_time_days * out.std_daily_demand.fillna(0) ** 2
            + out.mean_daily_demand.fillna(0) ** 2 * out.lead_time_std_days ** 2
        )).round(1)
        out["ss_ratio_to_recommended"] = (out.safety_stock_units / out.recommended_safety_stock.where(
            out.recommended_safety_stock > 0)).round(2)

        inv_cols = ["item_id", "location_id", "location_type", "on_hand", "in_transit_qty", "avg_daily_demand",
                    "days_of_supply"]
        out = out.merge(inv[inv_cols], on=["item_id", "location_id"], how="left")
        out["coverage_vs_ss"] = ((out.on_hand + out.in_transit_qty) / out.safety_stock_units.where(
            out.safety_stock_units > 0)).round(2)
        if level == Level.ITEM:
            out["location_id"] = None
        out["level"] = level.value
        out = self._keep_requested(out, requested, wmt_rows=level == Level.ITEM_DC)
        return self._annotate(out).round(3).reset_index(drop=True)

    # ------------------------------------------------------------------ forecast
    def forecast_accuracy(
        self, level: Level, item_ids: Iterable[str] | None = None, location_ids: Iterable[str] | None = None,
    ) -> pd.DataFrame:
        """Bias and WAPE over the lookback window, recent demand spike ratio and forward forecast.

        With the item cross-reference, accuracy is measured per repl group at every grain, because that
        is where forecasting happens (WMT item sales are added up to their group)."""
        level = Level(level)
        requested = _lst(item_ids)
        item_ids = self._related_ids(requested)
        _, stores = self._scope(level, _lst(location_ids))
        as_of = self.as_of
        lb = self.m.forecast_accuracy_lookback_days
        spike = self.m.spike_window_days
        start = as_of - timedelta(days=lb + 28)

        sales = self.source.fetch(TableName.SALES_HISTORY, {"item_id": item_ids, "location_id": stores},
                                  date_from=start, date_to=as_of)
        fc = self.source.fetch(TableName.FORECAST, {"item_id": item_ids, "location_id": stores},
                               date_from=start, date_to=as_of + timedelta(days=28))
        sales = self._roll(sales, TableName.SALES_HISTORY)
        fc = self._roll(fc, TableName.FORECAST)
        df = fc.merge(sales, on=["date", "item_id", "location_id"], how="left")
        if level == Level.ITEM_DC:
            df["location_id"] = df.location_id.map(self._store_to_dc()).astype(object)
        elif level == Level.ITEM:
            df["location_id"] = "ALL"
        df = df.groupby(["item_id", "location_id", "date"]).agg(
            units=("units", lambda s: s.sum(min_count=1)), forecast_units=("forecast_units", "sum")).reset_index()

        ts = pd.Timestamp(as_of)
        hist = df[(df.date > ts - pd.Timedelta(days=lb)) & (df.date <= ts) & df.units.notna()].copy()
        hist["abs_err"] = (hist.forecast_units - hist.units).abs()
        g = hist.groupby(["item_id", "location_id"])
        out = pd.DataFrame({
            "actual_units": g.units.sum(),
            "forecast_units": g.forecast_units.sum(),
            "abs_error": g.abs_err.sum(),
        })
        actual_safe = out.actual_units.where(out.actual_units > 0)
        out["bias_pct"] = ((out.forecast_units - out.actual_units) / actual_safe).round(3)
        out["wape"] = (out.abs_error / actual_safe).round(3)

        recent = df[(df.date > ts - pd.Timedelta(days=spike)) & (df.date <= ts)]
        baseline = df[(df.date > ts - pd.Timedelta(days=spike + 28)) & (df.date <= ts - pd.Timedelta(days=spike))]
        out["recent_daily_units"] = recent.groupby(["item_id", "location_id"]).units.mean()
        out["recent_daily_forecast"] = recent.groupby(["item_id", "location_id"]).forecast_units.mean()
        out["baseline_daily_units"] = baseline.groupby(["item_id", "location_id"]).units.mean()
        out["spike_ratio"] = (out.recent_daily_units / out.baseline_daily_units.where(out.baseline_daily_units > 0)).round(2)
        out["recent_units_total"] = recent.groupby(["item_id", "location_id"]).units.sum()
        fwd = df[df.date > ts]
        out["next_28d_forecast"] = fwd.groupby(["item_id", "location_id"]).forecast_units.sum()
        out = out.reset_index()
        if level == Level.ITEM:
            out["location_id"] = None
        if level == Level.ITEM_STORE and location_ids:
            out = out[out.location_id.isin(stores)]
        out["level"] = level.value
        out = self._keep_requested(out, requested, wmt_rows=False)
        return self._annotate(out).round(3).reset_index(drop=True)

    # ------------------------------------------------------------------ projection
    def projected_stockouts(
        self, level: Level, item_ids: Iterable[str] | None = None, location_ids: Iterable[str] | None = None,
        horizon_days: int | None = None,
    ) -> pd.DataFrame:
        """Day-by-day projection of available stock over the next ``horizon_days``.

        For every row at the requested grain::

            start stock      = on_hand - allocated (never below 0)
            each day d       : stock = stock + shipments arriving on day d - forecast demand on day d
            shipments        = open in-transit shipments, on their ETA; a shipment already past its ETA is
                               assumed to land ``overdue_assumed_arrival_days`` from today
            stockout day     = first day the stock cannot cover that day's demand
            units short      = forecast demand that cannot be served inside the horizon
            below-SS day     = first day stock drops below safety stock

        Only committed supply (stock on hand + shipments already moving) is counted; orders not yet
        placed are not. That is exactly the question "will we run out unless someone acts?".
        """
        level = Level(level)
        horizon = int(horizon_days or self.m.projection_horizon_days)
        item_ids, location_ids = _lst(item_ids), _lst(location_ids)
        inv = self.inventory_position(level, item_ids, location_ids)
        if inv.empty:
            return inv
        item_ids = self._related_ids(item_ids)
        targets, stores = self._scope(level, location_ids)
        as_of = pd.Timestamp(self.as_of)
        key_cols = ["item_id", "location_id"]
        inv["location_id"] = inv.location_id.fillna("ALL") if level == Level.ITEM else inv.location_id

        # --- daily forecast demand per grain (DC / network demand = sum of their stores)
        fc = self.source.fetch(TableName.FORECAST, {"item_id": item_ids, "location_id": stores},
                               date_from=self.as_of + timedelta(days=1),
                               date_to=self.as_of + timedelta(days=horizon))
        if level == Level.ITEM_DC:
            fc["location_id"] = fc.location_id.map(self._store_to_dc()).astype(object)
            if self.grouped:  # DCs plan per WMT item: prorate each repl group's forecast by actual sales %
                fc, shares = self._split_group_forecast(fc, item_ids, targets)
        else:
            fc = self._roll(fc, TableName.FORECAST)
        if level == Level.ITEM:
            fc["location_id"] = "ALL"
        fc["day"] = (fc.date - as_of).dt.days
        demand = fc.pivot_table(index=key_cols, columns="day", values="forecast_units", aggfunc="sum")
        demand = demand.reindex(columns=range(1, horizon + 1))

        # --- receipts per day from open shipments
        tr = self.source.fetch(TableName.IN_TRANSIT, {"item_id": item_ids})
        if level != Level.ITEM_DC:
            tr = self._roll(tr, TableName.IN_TRANSIT, level == Level.ITEM, loc_col="destination_id")
        tr = tr[tr.status == "in_transit"].copy()
        loc_type = self.locations().set_index("location_id").location_type
        if level == Level.ITEM_STORE:
            tr = tr[tr.destination_id.isin(targets)]
            tr["location_id"] = tr.destination_id
        elif level == Level.ITEM_DC:
            tr = tr[tr.destination_id.isin(targets)]
            tr["location_id"] = tr.destination_id
        else:  # network: anything moving towards any of our locations
            tr = tr[tr.destination_id.map(loc_type).notna()]
            tr["location_id"] = "ALL"
        eta_day = (tr.expected_arrival_date - as_of).dt.days
        tr["day"] = eta_day.where(eta_day >= 1, self.m.overdue_assumed_arrival_days).clip(upper=horizon + 1)
        receipts = tr.pivot_table(index=key_cols, columns="day", values="qty", aggfunc="sum")
        receipts = receipts.reindex(columns=range(1, horizon + 1))

        idx = pd.MultiIndex.from_frame(inv[key_cols])
        fallback = pd.to_numeric(inv.set_index(key_cols).avg_daily_demand, errors="coerce").fillna(0)
        dem = demand.reindex(idx).astype(float)
        dem = dem.apply(lambda col: col.fillna(fallback)).to_numpy(dtype=float)  # no forecast -> recent run rate
        rec = receipts.reindex(idx).fillna(0).to_numpy(dtype=float)
        stock = (inv.on_hand - inv.allocated).clip(lower=0).to_numpy(dtype=float)
        ss_today = inv.safety_stock_units.fillna(0).to_numpy(dtype=float)
        ss = np.repeat(ss_today[:, None], horizon, axis=1)  # one value per day
        if level != Level.ITEM:  # time-phased safety stock: each day's own value
            _, ss_daily = self.safety_stock({"item_id": item_ids, "location_id": targets}, horizon, roll="stores")
            if ss_daily is not None:
                phased = ss_daily.reindex(idx).to_numpy(dtype=float)
                ss = np.where(np.isnan(phased), ss, phased)

        committed = _walk(stock, rec, dem, ss)
        stockout_day, short = committed["stockout_day"], committed["short"]
        below_ss_day, min_stock = committed["below_ss_day"], committed["min_stock"]

        first_receipt = np.where(rec > 0, np.arange(1, horizon + 1), np.inf).min(axis=1)
        out = inv[key_cols + ["location_type", "on_hand", "allocated", "in_transit_qty", "overdue_in_transit_qty",
                              "safety_stock_units", "lead_time_days", "avg_daily_demand", "days_of_supply"]].copy()
        out["horizon_days"] = horizon
        out["forecast_demand_horizon"] = dem.sum(axis=1).round(1)
        out["receipts_horizon"] = rec.sum(axis=1)
        out["projected_stockout_day"] = stockout_day
        out["projected_stockout_date"] = [
            (self.as_of + timedelta(days=int(d))).isoformat() if not np.isnan(d) else None for d in stockout_day
        ]
        out["projected_units_short"] = short.round(1)
        out["projected_below_ss_day"] = below_ss_day
        out["max_safety_stock_horizon"] = ss.max(axis=1).round(1) if horizon else ss_today
        out["projected_min_stock"] = min_stock.round(1)
        out["next_receipt_day"] = np.where(np.isinf(first_receipt), np.nan, first_receipt)
        out["can_recover_with_new_order"] = out.projected_stockout_day > out.lead_time_days
        if level == Level.ITEM:
            out["location_id"] = None
        out["level"] = level.value
        extra = [c for c in ("repl_group_id", "item_grain", "wmt_items_in_group") if c in inv.columns]
        if extra:
            out[extra] = inv[extra].to_numpy()
        out = self._with_plan(out, level, idx, item_ids, targets, stock, rec, dem, ss, horizon)
        if level == Level.ITEM_DC and self.grouped:  # how each WMT item's share of the group demand was set
            used = shares.rename(columns={"share": "demand_share", "share_basis": "demand_share_basis"})
            out = out.merge(used[["item_id", "location_id", "demand_share", "demand_share_basis"]],
                            on=["item_id", "location_id"], how="left")
            out["demand_share"] = out.demand_share.round(3)
        return out.reset_index(drop=True)

    # ------------------------------------------------------------------ replenishment plan
    def _plan_rows(self, table: TableName, level: Level, item_ids, targets, date_from, date_to) -> pd.DataFrame:
        """Rows of a replenishment plan table at the requested grain (location_id "ALL" for the network)."""
        df = self.source.fetch(table, {"item_id": item_ids}, date_from=date_from, date_to=date_to)
        if df.empty:
            return df
        if level != Level.ITEM_DC:
            df = self._roll(df, table, level == Level.ITEM)
        if level == Level.ITEM:
            df = df[df.location_id.isin(set(self.locations().location_id))].copy()
            df["location_id"] = "ALL"
            if table in _ROLLUP:
                extra, agg = _ROLLUP[table]
                df = df.groupby([*extra, "item_id", "location_id"], as_index=False).agg(agg)
        else:
            df = df[df.location_id.isin(targets)].copy()
        return df

    def _blocked_orders(self, orders: pd.DataFrame, out: pd.DataFrame, level: Level, item_ids) -> np.ndarray:
        """Planned orders that can't be placed because the item-location has lost its validity or sourcing:
        order date from the start of the current drop until the day it is expected back (no end when it isn't
        expected back). Orders already ``released`` went out before and still count. A store judged by its
        DC's status keeps its orders, because those ship from the DC's own stock."""
        st = self.validity.status(level, out, item_ids)
        st = st[(st.supply_status == "lost") & (st.validity_from != "dc")]
        rows = orders[["item_id", "location_id", "order_date"]].merge(
            st[["item_id", "location_id", "days_since_drop_start", "expected_regain_day"]],
            on=["item_id", "location_id"], how="left")
        day = (rows.order_date - pd.Timestamp(self.as_of)).dt.days
        blocked = (rows.days_since_drop_start.notna() & (day >= -rows.days_since_drop_start)
                   & (day < rows.expected_regain_day.fillna(np.inf))).to_numpy(dtype=bool)
        if "status" in orders.columns:
            blocked = blocked & (orders.status.astype("string").str.lower().fillna("") != "released").to_numpy(dtype=bool)
        return blocked

    def _with_plan(self, out: pd.DataFrame, level: Level, idx: pd.MultiIndex, item_ids, targets,
                   stock: np.ndarray, rec: np.ndarray, dem: np.ndarray, ss: np.ndarray, horizon: int) -> pd.DataFrame:
        """Add what the replenishment plan says to the projection.

        * Plan orders: the same day-by-day walk, now also counting planned orders on their arrival date
          (an order whose arrival date has passed is assumed to land ``overdue_assumed_arrival_days`` from
          today). Tells whether the plan already covers a projected stockout.
        * Plan projection: the plan's own projected on hand per day; the first day it reaches zero, and
          what it shows on the day our projection runs out (a big gap means the plan's inputs are stale).
        """
        as_of = pd.Timestamp(self.as_of)
        n = len(out)
        key_cols = ["item_id", "location_id"]
        nan = np.full(n, np.nan)

        # --- plan orders
        has_orders = self.source.has_table(TableName.REPL_PLAN_ORDER)
        orders = pd.DataFrame()
        if has_orders:
            orders = self._plan_rows(TableName.REPL_PLAN_ORDER, level, item_ids, targets, None,
                                     self.as_of + timedelta(days=horizon))
            if "status" in orders.columns:
                orders = orders[orders.status.astype("string").str.lower().fillna("") != "cancelled"]
            orders = orders[orders.qty > 0].copy()
        out["blocked_plan_orders"], out["blocked_plan_qty"] = 0, 0.0
        if not orders.empty and level != Level.ITEM and self.m.validity_blocks_plan_orders and self.validity.loaded:
            blocked = self._blocked_orders(orders, out, level, item_ids)
            if blocked.any():
                hit = orders[blocked].groupby(key_cols).qty.agg(["count", "sum"]).reindex(idx).fillna(0)
                out["blocked_plan_orders"] = hit["count"].to_numpy(dtype=int)
                out["blocked_plan_qty"] = hit["sum"].to_numpy(dtype=float)
                orders = orders[~blocked]
        out["plan_orders_loaded"] = has_orders
        if has_orders and not orders.empty:
            arr = (orders.arrival_date - as_of).dt.days
            orders["day"] = arr.where(arr >= 1, self.m.overdue_assumed_arrival_days).clip(upper=horizon + 1)
            plan = orders.pivot_table(index=key_cols, columns="day", values="qty", aggfunc="sum")
            plan_rec = plan.reindex(columns=range(1, horizon + 1)).reindex(idx).fillna(0).to_numpy(dtype=float)
            first = orders.sort_values(["day", "arrival_date"]).groupby(key_cols).first()
            first = first.reindex(idx)
            out["plan_order_qty_horizon"] = plan_rec.sum(axis=1)
            out["next_plan_order_id"] = first.plan_order_id.to_numpy()
            out["next_plan_order_date"] = [d.date().isoformat() if pd.notna(d) else None for d in first.order_date]
            out["next_plan_order_arrival_day"] = first.day.to_numpy(dtype=float)
            out["next_plan_order_qty"] = first.qty.to_numpy(dtype=float)
        else:
            plan_rec = np.zeros_like(rec)
            out["plan_order_qty_horizon"] = 0.0
            out["next_plan_order_id"] = None
            out["next_plan_order_date"] = None
            out["next_plan_order_arrival_day"] = nan
            out["next_plan_order_qty"] = nan
        with_plan = _walk(stock, rec + plan_rec, dem, ss)
        out["with_plan_stockout_day"] = with_plan["stockout_day"]
        out["with_plan_stockout_date"] = [
            (self.as_of + timedelta(days=int(d))).isoformat() if not np.isnan(d) else None
            for d in with_plan["stockout_day"]
        ]
        out["with_plan_units_short"] = with_plan["short"].round(1)
        out["plan_covers_stockout"] = (out.projected_stockout_day.notna() & out.with_plan_stockout_day.isna()
                                       & has_orders)

        # --- plan projection
        has_proj = self.source.has_table(TableName.REPL_PLAN_PROJECTION)
        proj = pd.DataFrame()
        if has_proj:
            proj = self._plan_rows(TableName.REPL_PLAN_PROJECTION, level, item_ids, targets,
                                   self.as_of + timedelta(days=1), self.as_of + timedelta(days=horizon))
        if has_proj and not proj.empty:
            proj["day"] = (proj.date - as_of).dt.days
            grid = proj.pivot_table(index=key_cols, columns="day", values="projected_on_hand", aggfunc="sum")
            p = grid.reindex(columns=range(1, horizon + 1)).reindex(idx).to_numpy(dtype=float)
        else:
            p = np.full((n, horizon), np.nan)
        loaded = ~np.isnan(p).all(axis=1) if horizon else np.zeros(n, dtype=bool)
        out["plan_projection_loaded"] = loaded
        with np.errstate(invalid="ignore"):
            out["plan_projection_stockout_day"] = _first_day(np.nan_to_num(p, nan=np.inf) <= 0)
            out["plan_projection_below_ss_day"] = _first_day(np.nan_to_num(p, nan=np.inf) < ss)
            out["plan_projection_min_on_hand"] = np.where(loaded, np.nanmin(np.where(np.isnan(p), np.inf, p), axis=1)
                                                          if horizon else np.nan, np.nan)
        out["plan_projection_stockout_date"] = [
            (self.as_of + timedelta(days=int(d))).isoformat() if not np.isnan(d) else None
            for d in out.plan_projection_stockout_day
        ]
        # what the plan shows on the day we run out (with plan orders counted)
        ours = out.with_plan_stockout_day.to_numpy(dtype=float)
        at = np.full(n, np.nan)
        hit = ~np.isnan(ours)
        if hit.any():
            rows = np.where(hit)[0]
            at[rows] = p[rows, ours[rows].astype(int) - 1]
        out["plan_projection_at_our_stockout"] = at
        return out
