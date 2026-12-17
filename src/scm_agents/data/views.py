"""Analytic views built on top of any :class:`DataSource`.

Every view returns one row per *grain*:

* ``item``        - item across the whole network (stores + DCs summed)
* ``item_store``  - item x store
* ``item_dc``     - item x DC (DC demand = sum of the stores it serves)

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


def _lst(values: Iterable[str] | None) -> list[str] | None:
    return list(values) if values else None


class SupplyChainViews:
    def __init__(self, source: DataSource, metrics: MetricsConfig | None = None):
        self.source = source
        self.m = metrics or MetricsConfig()
        self._locations: pd.DataFrame | None = None

    # ------------------------------------------------------------------ helpers
    @property
    def as_of(self) -> date:
        return self.source.as_of_date()

    def locations(self) -> pd.DataFrame:
        if self._locations is None:
            self._locations = self.source.fetch(TableName.LOCATIONS)
        return self._locations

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

    def safety_stock(self, filters, horizon_days: int = 0) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        """Safety stock in effect today, plus (for time-phased data) the value for each future day.

        Returns ``(today, daily)``. ``today`` has one row per item-location. When the table has a
        ``date`` column (one row per item-location per day), today's row is the latest one on or
        before the as-of date (or the first one after it if the plan starts later), and ``daily`` is
        indexed by (item_id, location_id) with columns 1..horizon_days holding that day's safety
        stock (carried forward over missing days). Without a ``date`` column ``daily`` is None and
        the single row applies to every day.
        """
        keys = ["item_id", "location_id"]
        as_of = pd.Timestamp(self.as_of)
        ss = self.source.fetch(TableName.SAFETY_STOCK, filters,
                               date_from=self.as_of - timedelta(days=self.m.safety_stock_lookback_days),
                               date_to=self.as_of + timedelta(days=max(horizon_days, 0)))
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

    def _demand_stats(self, item_ids, store_ids, days: int) -> pd.DataFrame:
        """Average / std daily demand per item x store over the last ``days`` days, plus last sale date."""
        as_of = self.as_of
        sales = self.source.fetch(
            TableName.SALES_HISTORY,
            {"item_id": item_ids, "location_id": store_ids},
            date_from=as_of - timedelta(days=max(days, 90)),
            date_to=as_of,
        )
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

        snap = self.source.fetch(TableName.INVENTORY_SNAPSHOT, {"item_id": item_ids, "location_id": targets + stores},
                                 date_from=as_of, date_to=as_of)
        transit = self.source.fetch(TableName.IN_TRANSIT, {"item_id": item_ids, "destination_id": targets + stores})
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

        ss, _ = self.safety_stock({"item_id": item_ids, "location_id": targets + stores})
        demand = self._demand_stats(item_ids, stores, self.m.demand_lookback_days)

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
        return out.reset_index(drop=True).round(3)

    def in_transit_detail(
        self, item_ids: Iterable[str] | None = None, location_ids: Iterable[str] | None = None, overdue_only: bool = False
    ) -> pd.DataFrame:
        as_of = self.as_of
        df = self.source.fetch(TableName.IN_TRANSIT, {"item_id": _lst(item_ids), "destination_id": _lst(location_ids)})
        df = df[df.status == "in_transit"].copy()
        df["days_overdue"] = (pd.Timestamp(as_of) - df.expected_arrival_date).dt.days.clip(lower=0)
        if overdue_only:
            df = df[df.days_overdue > self.m.overdue_grace_days]
        return df.sort_values("days_overdue", ascending=False).reset_index(drop=True)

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
        item_ids = _lst(item_ids)
        targets, stores = self._scope(level, _lst(location_ids))
        ss, _ = self.safety_stock({"item_id": item_ids, "location_id": targets + stores})

        lookback = max(self.m.demand_lookback_days, 56)
        sales = self.source.fetch(TableName.SALES_HISTORY, {"item_id": item_ids, "location_id": stores},
                                  date_from=self.as_of - timedelta(days=lookback), date_to=self.as_of)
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
        return out.round(3).reset_index(drop=True)

    # ------------------------------------------------------------------ forecast
    def forecast_accuracy(
        self, level: Level, item_ids: Iterable[str] | None = None, location_ids: Iterable[str] | None = None,
    ) -> pd.DataFrame:
        """Bias and WAPE over the lookback window, recent demand spike ratio and forward forecast."""
        level = Level(level)
        item_ids = _lst(item_ids)
        _, stores = self._scope(level, _lst(location_ids))
        as_of = self.as_of
        lb = self.m.forecast_accuracy_lookback_days
        spike = self.m.spike_window_days
        start = as_of - timedelta(days=lb + 28)

        sales = self.source.fetch(TableName.SALES_HISTORY, {"item_id": item_ids, "location_id": stores},
                                  date_from=start, date_to=as_of)
        fc = self.source.fetch(TableName.FORECAST, {"item_id": item_ids, "location_id": stores},
                               date_from=start, date_to=as_of + timedelta(days=28))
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
        return out.round(3).reset_index(drop=True)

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
        elif level == Level.ITEM:
            fc["location_id"] = "ALL"
        fc["day"] = (fc.date - as_of).dt.days
        demand = fc.pivot_table(index=key_cols, columns="day", values="forecast_units", aggfunc="sum")
        demand = demand.reindex(columns=range(1, horizon + 1))

        # --- receipts per day from open shipments
        tr = self.source.fetch(TableName.IN_TRANSIT, {"item_id": item_ids})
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
            _, ss_daily = self.safety_stock({"item_id": item_ids, "location_id": targets}, horizon)
            if ss_daily is not None:
                phased = ss_daily.reindex(idx).to_numpy(dtype=float)
                ss = np.where(np.isnan(phased), ss, phased)

        n = len(inv)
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
        return out.reset_index(drop=True)
