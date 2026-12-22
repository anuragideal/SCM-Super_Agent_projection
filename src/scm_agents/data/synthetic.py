"""Synthetic supply chain data, and a plain CSV data source.

``SyntheticDataGenerator`` writes one CSV per logical table. To exercise every rule it injects
problems (negative stock, late shipments, ...) at the rates in ``anomaly_rates``; the list of what
it injected stays in memory (``generator.planted``) for the automated tests and is never written
to the data folder. ``CsvDataSource`` reads a folder of the same CSVs, for example a test set you
prepared yourself.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from scm_agents.config import SyntheticConfig
from scm_agents.data.base import DATE_COLUMNS, ID_COLUMNS, OPTIONAL_TABLES, DataSource, Filters, TableName

log = logging.getLogger(__name__)

CHAMBERS = {"Frozen": "Frozen", "Dairy": "Chilled", "Produce": "Chilled"}  # everything else: Ambient
#: Department number per category in the synthetic data.
DEPARTMENTS = {"Beverages": "10", "Snacks": "11", "Household": "20", "Personal Care": "21", "Frozen": "30",
               "Dairy": "31", "Produce": "32", "Pet": "40"}
CATEGORIES = ["Beverages", "Snacks", "Household", "Personal Care", "Frozen", "Dairy", "Produce", "Pet"]
REGIONS = ["North", "South", "East", "West", "Central"]
#: City per region for the synthetic map: the DC first, then its stores (name, latitude, longitude).
REGION_CITIES = {
    "North": [("Chicago", 41.88, -87.63), ("Milwaukee", 43.04, -87.91), ("Minneapolis", 44.98, -93.27),
              ("Detroit", 42.33, -83.05), ("Indianapolis", 39.77, -86.16), ("Madison", 43.07, -89.40),
              ("Grand Rapids", 42.96, -85.67)],
    "South": [("Dallas", 32.78, -96.80), ("Houston", 29.76, -95.37), ("Austin", 30.27, -97.74),
              ("Atlanta", 33.75, -84.39), ("New Orleans", 29.95, -90.07), ("Nashville", 36.16, -86.78),
              ("Oklahoma City", 35.47, -97.52)],
    "East": [("Newark", 40.74, -74.17), ("New York", 40.71, -74.01), ("Philadelphia", 39.95, -75.17),
             ("Boston", 42.36, -71.06), ("Baltimore", 39.29, -76.61), ("Pittsburgh", 40.44, -80.00),
             ("Hartford", 41.76, -72.69)],
    "West": [("Reno", 39.53, -119.81), ("Los Angeles", 34.05, -118.24), ("San Francisco", 37.77, -122.42),
             ("Seattle", 47.61, -122.33), ("Portland", 45.52, -122.68), ("Phoenix", 33.45, -112.07),
             ("Denver", 39.74, -104.99)],
    "Central": [("Kansas City", 39.10, -94.58), ("St. Louis", 38.63, -90.20), ("Omaha", 41.26, -95.94),
                ("Des Moines", 41.59, -93.62), ("Wichita", 37.69, -97.34), ("Tulsa", 36.15, -95.99),
                ("Little Rock", 34.75, -92.29)],
}
ANSWER_KEY = "planted_anomalies"


class SyntheticDataGenerator:
    """Creates a consistent, seeded data set for items x stores x DCs."""

    def __init__(self, cfg: SyntheticConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.as_of = cfg.as_of_date or date.today()
        self.planted: list[dict] = []

    # ------------------------------------------------------------------ public
    def generate(self) -> dict[str, pd.DataFrame]:
        items = self._items()
        locations = self._locations()
        stores = locations[locations.location_type == "store"]
        dcs = locations[locations.location_type == "dc"]

        rates = self._base_rates(items, stores)                   # item x store daily demand
        sales, forecast = self._sales_and_forecast(rates)
        ss = self._safety_stock(items, locations, rates)
        snapshot, transit = self._inventory(items, stores, dcs, rates, ss)

        tables = {
            "items": items,
            "locations": locations,
            "sales_history": sales,
            "forecast": forecast,
            "safety_stock": ss,
            "inventory_snapshot": snapshot,
            "in_transit": transit,
        }
        self._plan_block: dict[tuple[str, str], int] = {}
        self._plan_stale: dict[tuple[str, str], float] = {}
        self._off: dict[tuple[str, str], list[tuple[str, int, int]]] = {}  # (signal, first day ago, last day ago)
        self._plant_anomalies(tables, rates)
        tables["repl_plan_order"], tables["repl_plan_projection"] = self._replenishment_plan(tables)
        tables["validity_items"] = items[["item_id"]].copy()
        tables["item_validity"] = self._item_validity(items, locations)
        return tables

    def planted_anomalies(self) -> pd.DataFrame:
        """What was injected by the last ``generate()`` (for tests; not written to disk)."""
        return pd.DataFrame(self.planted, columns=["rule", "item_id", "location_id", "note"])

    def write(self, path: str | Path) -> dict[str, pd.DataFrame]:
        tables = self.generate()
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        for name, df in tables.items():
            df.to_csv(out / f"{name}.csv", index=False)
        (out / f"{ANSWER_KEY}.csv").unlink(missing_ok=True)  # older versions wrote an answer key here
        (out / SETTINGS_FILE).write_text(generator_settings(self.cfg), encoding="utf-8")
        log.info("Synthetic data written to %s (%s planted anomalies)", out, len(self.planted))
        return tables

    # ------------------------------------------------------------------ master data
    def _items(self) -> pd.DataFrame:
        n = self.cfg.n_items
        return pd.DataFrame(
            {
                "item_id": [str(self.cfg.item_id_start + i) for i in range(n)],
                "item_name": [f"Item {self.cfg.item_id_start + i}" for i in range(n)],
                "category": self.rng.choice(CATEGORIES, n),
                "vendor_lead_time_days": self.rng.integers(7, 22, n),
            }
        ).assign(chamber=lambda d: d.category.map(CHAMBERS).fillna("Ambient"),
                 department=lambda d: d.category.map(DEPARTMENTS))

    def _locations(self) -> pd.DataFrame:
        rows = []
        store_no = self.cfg.store_id_start
        for d in range(1, self.cfg.n_dcs + 1):
            dc_id = str(self.cfg.dc_id_start + d - 1)
            region = REGIONS[(d - 1) % len(REGIONS)]
            cities = REGION_CITIES[region]
            shift = 1.5 * ((d - 1) // len(REGIONS))  # more DCs than regions: move the copy a little
            city, lat, lon = cities[0]
            rows.append({"location_id": dc_id, "location_type": "dc", "parent_dc_id": None, "region": region,
                         "location_name": f"{city} DC", "latitude": lat - shift, "longitude": lon + shift})
            for s in range(1, self.cfg.stores_per_dc + 1):
                city, lat, lon = cities[1 + (s - 1) % (len(cities) - 1)]
                lap = (s - 1) // (len(cities) - 1)  # more stores than cities: a second store nearby
                rows.append(
                    {
                        "location_id": str(store_no + s - 1),
                        "location_type": "store",
                        "parent_dc_id": dc_id,
                        "region": region,
                        "location_name": f"{city}" + (f" #{lap + 1}" if lap else ""),
                        "latitude": round(lat - shift + 0.25 * lap, 2),
                        "longitude": round(lon + shift + 0.25 * lap, 2),
                    }
                )
            store_no += self.cfg.stores_per_dc
        return pd.DataFrame(rows)

    def _base_rates(self, items: pd.DataFrame, stores: pd.DataFrame) -> pd.DataFrame:
        item_pop = self.rng.lognormal(mean=0.6, sigma=0.8, size=len(items))
        store_size = self.rng.uniform(0.6, 1.6, size=len(stores))
        grid = pd.MultiIndex.from_product([items.item_id, stores.location_id], names=["item_id", "location_id"])
        rate = np.outer(item_pop, store_size).ravel()
        df = grid.to_frame(index=False)
        df["rate"] = np.clip(rate, 0.05, 40)
        df["parent_dc_id"] = df.location_id.map(stores.set_index("location_id").parent_dc_id)
        return df

    # ------------------------------------------------------------------ demand
    def _sales_and_forecast(self, rates: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        hist_days = self.cfg.history_days
        start = self.as_of - timedelta(days=hist_days)
        hist_dates = pd.date_range(start, periods=hist_days, freq="D")
        all_dates = pd.date_range(start, periods=hist_days + self.cfg.forecast_horizon_days, freq="D")
        weekly = np.array([0.9, 0.85, 0.9, 1.0, 1.15, 1.3, 1.1])  # Mon..Sun

        n_pairs = len(rates)
        season_all = weekly[all_dates.day_of_week.values]
        expected = np.outer(rates.rate.values, season_all)                  # pairs x days
        units = self.rng.poisson(expected[:, :hist_days])
        fcst_noise = self.rng.normal(1.0, 0.08, size=expected.shape)
        fcst = np.round(np.clip(expected * fcst_noise, 0, None), 2)

        sales = pd.DataFrame(
            {
                "date": np.tile(hist_dates.values, n_pairs),
                "item_id": np.repeat(rates.item_id.values, hist_days),
                "location_id": np.repeat(rates.location_id.values, hist_days),
                "units": units.ravel(),
            }
        )
        forecast = pd.DataFrame(
            {
                "date": np.tile(all_dates.values, n_pairs),
                "item_id": np.repeat(rates.item_id.values, len(all_dates)),
                "location_id": np.repeat(rates.location_id.values, len(all_dates)),
                "forecast_units": fcst.ravel(),
            }
        )
        return sales, forecast

    # ------------------------------------------------------------------ policy
    def _safety_stock(self, items: pd.DataFrame, locations: pd.DataFrame, rates: pd.DataFrame) -> pd.DataFrame:
        rows = []
        vendor_lt = items.set_index("item_id").vendor_lead_time_days
        dc_rate = rates.groupby(["item_id", "parent_dc_id"]).rate.sum()
        for r in rates.itertuples():
            lt = int(self.rng.integers(2, 5))
            rows.append(self._ss_row(r.item_id, r.location_id, r.rate, lt, 0.5, 0.95))
        for (item_id, dc_id), rate in dc_rate.items():
            lt = int(vendor_lt[item_id])
            rows.append(self._ss_row(item_id, dc_id, rate, lt, lt * 0.2, 0.98))
        return pd.DataFrame(rows)

    def _ss_row(self, item_id: str, loc: str, rate: float, lt: int, lt_std: float, sl: float) -> dict:
        sigma_d = np.sqrt(rate) * 1.1  # Poisson-ish demand + weekly seasonality
        z = NormalDist().inv_cdf(sl)
        rec = z * np.sqrt(lt * sigma_d**2 + (rate**2) * lt_std**2)
        configured = max(1.0, round(rec * self.rng.uniform(0.9, 1.1)))
        return {
            "item_id": item_id,
            "location_id": loc,
            "service_level": sl,
            "safety_stock_units": configured,
            "lead_time_days": lt,
            "lead_time_std_days": round(lt_std, 2),
        }

    # ------------------------------------------------------------------ inventory
    def _inventory(self, items, stores, dcs, rates, ss) -> tuple[pd.DataFrame, pd.DataFrame]:
        ss_idx = ss.set_index(["item_id", "location_id"]).safety_stock_units
        snap_rows, transit_rows = [], []
        ship_no = 0

        for r in rates.itertuples():
            ss_units = ss_idx[(r.item_id, r.location_id)]
            on_hand = int(round(ss_units + r.rate * self.rng.uniform(4, 14)))
            snap_rows.append(self._snap(r.item_id, r.location_id, on_hand, r.rate))
            if self.rng.random() < 0.35:  # regular replenishment on the road
                ship_no += 1
                transit_rows.append(
                    self._shipment(ship_no, r.item_id, r.parent_dc_id, r.location_id,
                                   max(1, int(r.rate * self.rng.uniform(3, 7))), eta_days=int(self.rng.integers(0, 4)))
                )

        dc_rate = rates.groupby(["item_id", "parent_dc_id"]).rate.sum()
        for (item_id, dc_id), rate in dc_rate.items():
            ss_units = ss_idx[(item_id, dc_id)]
            on_hand = int(round(ss_units + rate * self.rng.uniform(8, 25)))
            snap_rows.append(self._snap(item_id, dc_id, on_hand, rate))
            if self.rng.random() < 0.5:
                ship_no += 1
                transit_rows.append(
                    self._shipment(ship_no, item_id, "VENDOR", dc_id,
                                   max(1, int(rate * self.rng.uniform(7, 14))), eta_days=int(self.rng.integers(1, 15)))
                )
        return pd.DataFrame(snap_rows), pd.DataFrame(transit_rows)

    def _snap(self, item_id: str, loc: str, on_hand: int, rate: float) -> dict:
        return {
            "snapshot_date": pd.Timestamp(self.as_of),
            "item_id": item_id,
            "location_id": loc,
            "on_hand": on_hand,
            "allocated": int(max(0, on_hand * self.rng.uniform(0, 0.1))),
            "on_order": int(rate * self.rng.uniform(0, 5)) if self.rng.random() < 0.3 else 0,
        }

    def _shipment(self, n: int, item_id: str, origin: str, dest: str, qty: int, eta_days: int) -> dict:
        eta = self.as_of + timedelta(days=eta_days)
        return {
            "shipment_id": f"SHP-{n:06d}",
            "item_id": item_id,
            "origin_id": origin,
            "destination_id": dest,
            "qty": int(qty),
            "ship_date": pd.Timestamp(eta - timedelta(days=int(self.rng.integers(2, 6)))),
            "expected_arrival_date": pd.Timestamp(eta),
            "status": "in_transit",
        }

    # ------------------------------------------------------------------ anomalies
    def _plant_anomalies(self, t: dict[str, pd.DataFrame], rates: pd.DataFrame) -> None:
        cfg_rates = self.cfg.anomaly_rates
        snap, transit, ss = t["inventory_snapshot"], t["in_transit"], t["safety_stock"]
        sales, fcst = t["sales_history"], t["forecast"]
        as_of_ts = pd.Timestamp(self.as_of)

        busy = rates[rates.rate >= 1.5].sample(frac=1.0, random_state=self.cfg.seed)
        pool = list(zip(busy.item_id, busy.location_id))
        used: set[tuple[str, str]] = set()
        n_pairs = len(rates)

        def take(kind: str) -> list[tuple[str, str]]:
            k = max(1, int(round(cfg_rates.get(kind, 0) * n_pairs))) if cfg_rates.get(kind, 0) > 0 else 0
            picked = []
            while pool and len(picked) < k:
                pair = pool.pop()
                if pair not in used:
                    used.add(pair)
                    picked.append(pair)
            return picked

        def snap_mask(item, loc):
            return (snap.item_id == item) & (snap.location_id == loc)

        def drop_transit(item, loc):
            t["in_transit"] = transit_ref[0] = transit_ref[0][
                ~((transit_ref[0].item_id == item) & (transit_ref[0].destination_id == loc))
            ]

        transit_ref = [transit]
        next_ship = [len(transit) + 1000]

        def add_transit(item, origin, loc, qty, eta_offset):
            next_ship[0] += 1
            row = self._shipment(next_ship[0], item, origin, loc, qty, eta_offset)
            transit_ref[0] = pd.concat([transit_ref[0], pd.DataFrame([row])], ignore_index=True)
            t["in_transit"] = transit_ref[0]

        parent = dict(zip(rates.location_id, rates.parent_dc_id))
        rate_of = {(r.item_id, r.location_id): r.rate for r in rates.itertuples()}

        for item, loc in take("negative_on_hand"):
            snap.loc[snap_mask(item, loc), "on_hand"] = -int(self.rng.integers(2, 15))
            self._record("negative_on_hand", item, loc, "on_hand set negative (receiving / shrink posting error)")

        for item, loc in take("stockout_with_inbound"):
            snap.loc[snap_mask(item, loc), "on_hand"] = 0
            drop_transit(item, loc)
            add_transit(item, parent[loc], loc, int(rate_of[(item, loc)] * 6) + 1, eta_offset=2)
            self._record("stockout_with_inbound", item, loc, "on_hand 0 while a shipment is 2 days out")

        for item, loc in take("stockout"):
            snap.loc[snap_mask(item, loc), "on_hand"] = 0
            snap.loc[snap_mask(item, loc), "on_order"] = 0
            drop_transit(item, loc)
            self._record("stockout", item, loc, "on_hand 0 and nothing inbound")

        for item, loc in take("overdue_in_transit"):
            drop_transit(item, loc)
            add_transit(item, parent[loc], loc, int(rate_of[(item, loc)] * 5) + 1,
                        eta_offset=-int(self.rng.integers(4, 11)))
            self._record("overdue_in_transit", item, loc, "shipment ETA 4-10 days in the past, still in transit")

        for item, loc in take("overstock"):
            snap.loc[snap_mask(item, loc), "on_hand"] = int(rate_of[(item, loc)] * self.rng.uniform(160, 300)) + 25
            self._record("overstock", item, loc, "on_hand set to 160-300 days of supply")

        for item, loc in take("phantom_inventory"):
            snap.loc[snap_mask(item, loc), "on_hand"] = int(max(12, rate_of[(item, loc)] * 6))
            recent = (sales.item_id == item) & (sales.location_id == loc) & (sales.date >= as_of_ts - pd.Timedelta(days=12))
            sales.loc[recent, "units"] = 0
            self._record("phantom_inventory", item, loc, "no sales for 12 days although system shows stock")

        for item, loc in take("projected_stockout"):
            snap.loc[snap_mask(item, loc), "on_hand"] = int(max(2, rate_of[(item, loc)] * 1.5))
            snap.loc[snap_mask(item, loc), "allocated"] = 0
            drop_transit(item, loc)
            self._record("projected_stockout", item, loc, "on hand covers ~1.5 days of demand, nothing inbound")

        for item, loc in take("safety_stock_misconfigured"):
            m = (ss.item_id == item) & (ss.location_id == loc)
            factor = 0.25 if self.rng.random() < 0.5 else 2.8
            ss.loc[m, "safety_stock_units"] = max(1, round(float(ss.loc[m, "safety_stock_units"].iloc[0]) * factor))
            kind = "safety_stock_too_low" if factor < 1 else "safety_stock_too_high"
            self._record(kind, item, loc, f"configured safety stock multiplied by {factor}")

        for item, loc in take("forecast_bias"):
            m = (fcst.item_id == item) & (fcst.location_id == loc) & (fcst.date >= as_of_ts - pd.Timedelta(days=40))
            factor = 1.8 if self.rng.random() < 0.5 else 0.45
            fcst.loc[m, "forecast_units"] = (fcst.loc[m, "forecast_units"] * factor).round(2)
            self._record("forecast_bias", item, loc, f"forecast multiplied by {factor} for the last 40 days")

        for item, loc in take("demand_spike"):
            m = (sales.item_id == item) & (sales.location_id == loc) & (sales.date >= as_of_ts - pd.Timedelta(days=7))
            sales.loc[m, "units"] = (sales.loc[m, "units"] * self.rng.uniform(3, 4.5)).round().astype(int) + 3
            self._record("demand_spike", item, loc, "last 7 days sales multiplied 3-4.5x")

        # DC heavy while its stores starve (item x DC level)
        k = int(round(cfg_rates.get("dc_store_imbalance", 0) * t["safety_stock"].location_id.isin(t["locations"].query("location_type == 'dc'").location_id).sum()))
        dc_pairs = rates.groupby(["item_id", "parent_dc_id"]).rate.sum().reset_index()
        dc_pairs = dc_pairs[dc_pairs.rate >= 3].sample(frac=1.0, random_state=self.cfg.seed + 1).head(k)
        for r in dc_pairs.itertuples():
            item, dc = r.item_id, r.parent_dc_id
            snap.loc[snap_mask(item, dc), "on_hand"] = int(r.rate * 70)
            child = rates[(rates.item_id == item) & (rates.parent_dc_id == dc)].location_id.tolist()
            starved = child[: max(1, int(len(child) * 0.7))]
            for s in starved:
                if (item, s) in used:
                    continue
                used.add((item, s))
                snap.loc[snap_mask(item, s), "on_hand"] = int(self.rng.integers(0, 2))
                drop_transit(item, s)
            self._record("dc_store_imbalance", item, dc, f"DC holds ~70 days of supply; {len(starved)} stores starved")

        # a DC out of stock on a few of its busiest items (shows a red DC on the map)
        share = cfg_rates.get("dc_stockout", 0)
        dc_ids = sorted(t["locations"].query("location_type == 'dc'").location_id)
        n_dc = int(round(share * len(dc_ids))) if share > 0 else 0
        taken = {(r["item_id"], r["location_id"]) for r in self.planted}
        for dc in dc_ids[:n_dc]:
            busiest = rates[rates.parent_dc_id == dc].groupby("item_id").rate.sum().sort_values(ascending=False)
            for item in [i for i in busiest.index if (i, dc) not in taken][:2]:
                snap.loc[snap_mask(item, dc), ["on_hand", "allocated", "on_order"]] = 0
                drop_transit(item, dc)
                self._record("dc_stockout", item, dc, "DC on_hand 0 and nothing inbound")

        # replenishment plan problems (the plan itself is built afterwards, in _replenishment_plan)
        lt_of = dict(zip(zip(ss.item_id, ss.location_id), ss.lead_time_days))
        for item, loc in take("plan_gap"):
            snap.loc[snap_mask(item, loc), "on_hand"] = int(max(2, rate_of[(item, loc)] * 1.5))
            snap.loc[snap_mask(item, loc), "allocated"] = 0
            drop_transit(item, loc)
            self._plan_block[(item, loc)] = int(lt_of[(item, loc)]) + 3
            self._record("plan_projected_stockout", item, loc,
                         "on hand covers ~1.5 days, nothing inbound, and the plan has no order until after lead time + 2")
        for item, loc in take("plan_projection_mismatch"):
            rate = rate_of[(item, loc)]
            self._plan_stale[(item, loc)] = float(rate * 10)   # the plan still thinks 10 days of stock is there
            self._plan_block[(item, loc)] = int(lt_of[(item, loc)]) + 3
            snap.loc[snap_mask(item, loc), "on_hand"] = int(max(2, rate * 1.5))
            snap.loc[snap_mask(item, loc), "allocated"] = 0
            drop_transit(item, loc)
            self._record("plan_projection_mismatch", item, loc,
                         "plan built on ~10 days of stock, real on hand covers ~1.5 days")

        # validity / sourcing drops (the daily status table itself is built afterwards, in _item_validity)
        def set_stock(item, loc, units):
            snap.loc[snap_mask(item, loc), "on_hand"] = int(units)
            snap.loc[snap_mask(item, loc), ["allocated", "on_order"]] = 0
            drop_transit(item, loc)

        for item, loc in take("validity_drop_stockout"):
            set_stock(item, loc, 0)
            self._off[(item, loc)] = [("is_valid", 5, 3)]
            self._record("stockout_after_validity_drop", item, loc, "not valid for 3 days, back 2 days ago, shelf empty")
        for item, loc in take("validity_drop_risk"):
            set_stock(item, loc, max(2, rate_of[(item, loc)] * 1.5))
            self._off[(item, loc)] = [("is_valid", 1, 0)]
            self._record("validity_drop_stockout_risk", item, loc, "not valid since yesterday, ~1.5 days of stock")
        for item, loc in take("intermittent_sourcing"):
            set_stock(item, loc, rate_of[(item, loc)] * 25)
            self._off[(item, loc)] = [("is_valid", 40, 38), ("sourcing_active", 24, 22), ("is_valid", 9, 8)]
            self._record("intermittent_sourcing", item, loc, "three drops of 2-3 days, enough stock today")
        for item, loc in take("sourcing_lost"):
            set_stock(item, loc, rate_of[(item, loc)] * 40)
            self._off[(item, loc)] = [("sourcing_active", 11, 0)]
            self._record("sourcing_lost", item, loc, "sourcing inactive for 12 days, ~40 days of stock")
        if cfg_rates.get("validity_drop_risk", 0) > 0:  # and two items that can't be ordered into the last DC
            taken = {(r["item_id"], r["location_id"]) for r in self.planted}
            busiest = rates[rates.parent_dc_id == dc_ids[-1]].groupby("item_id").rate.sum().sort_values(ascending=False)
            for item in [i for i in busiest.index if (i, dc_ids[-1]) not in taken][:2]:
                set_stock(item, dc_ids[-1], busiest[item] * 3)
                self._off[(item, dc_ids[-1])] = [("is_valid", 1, 0)]
                self._record("validity_drop_stockout_risk", item, dc_ids[-1], "not valid at the DC, ~3 days of stock")

    # ------------------------------------------------------------------ item validity
    def _item_validity(self, items: pd.DataFrame, locations: pd.DataFrame, days: int = 60) -> pd.DataFrame:
        """Daily status per item and location: Y everywhere except on the days in ``self._off``."""
        dates = pd.date_range(end=pd.Timestamp(self.as_of), periods=days, freq="D")
        df = pd.MultiIndex.from_product([items.item_id, locations.location_id, dates],
                                        names=["item_id", "location_id", "date"]).to_frame(index=False)
        df["is_valid"], df["sourcing_active"] = "Y", "Y"
        start = {k: n * days for n, k in enumerate(
            pd.MultiIndex.from_product([items.item_id, locations.location_id]))}
        for key, spells in self._off.items():
            for signal, first, last in spells:
                a = start[key] + days - 1
                df.loc[a - first:a - last, signal] = "N"
        return df[["date", "item_id", "location_id", "is_valid", "sourcing_active"]]

    # ------------------------------------------------------------------ replenishment plan
    def _replenishment_plan(self, t: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
        """A simple replenishment plan per item-location: walk forecast demand forward from today's stock and
        the shipments already moving; whenever the next day would end below safety stock, plan an order that
        lands that day and refills to safety stock + ``review_days`` of demand. Order date = arrival - lead
        time (today at the earliest). Returns (plan orders, plan projection of end-of-day stock)."""
        review_days = 7
        horizon = self.cfg.forecast_horizon_days
        as_of = pd.Timestamp(self.as_of)
        locs = t["locations"]
        parent = dict(zip(locs.location_id, locs.parent_dc_id))
        dcs = set(locs.loc[locs.location_type == "dc", "location_id"])

        fc = t["forecast"]
        fc = fc[(fc.date > as_of) & (fc.date <= as_of + pd.Timedelta(days=horizon))].copy()
        fc["day"] = (fc.date - as_of).dt.days
        dc_fc = fc.assign(location_id=fc.location_id.map(parent))
        demand = pd.concat([fc, dc_fc]).pivot_table(index=["item_id", "location_id"], columns="day",
                                                     values="forecast_units", aggfunc="sum")
        snap = t["inventory_snapshot"].set_index(["item_id", "location_id"])
        idx = snap.index
        dem = demand.reindex(idx).reindex(columns=range(1, horizon + 1)).fillna(0).to_numpy(dtype=float)

        tr = t["in_transit"]
        tr = tr[tr.status == "in_transit"].copy()
        eta = (tr.expected_arrival_date - as_of).dt.days
        tr["day"] = eta.where(eta >= 1, 2)
        tr = tr[tr.day <= horizon]
        rec = tr.pivot_table(index=["item_id", "destination_id"], columns="day", values="qty", aggfunc="sum")
        rec.index = rec.index.rename(["item_id", "location_id"])
        rec = rec.reindex(idx).reindex(columns=range(1, horizon + 1)).fillna(0).to_numpy(dtype=float)

        ss_tab = t["safety_stock"].set_index(["item_id", "location_id"])
        ss = ss_tab.safety_stock_units.reindex(idx).fillna(0).to_numpy(dtype=float)
        lt = ss_tab.lead_time_days.reindex(idx).fillna(3).to_numpy(dtype=int)
        rate = dem.mean(axis=1)
        stock = (snap.on_hand - snap.allocated).clip(lower=0).to_numpy(dtype=float)
        stale = np.array([self._plan_stale.get(k, np.nan) for k in idx])
        stock = np.where(np.isnan(stale), stock, np.maximum(stock, stale))
        block = np.array([self._plan_block.get(k, 1) for k in idx])

        planned = np.zeros_like(dem)
        proj = np.zeros_like(dem)
        for d in range(horizon):
            stock = stock + rec[:, d]
            need = (stock - dem[:, d] < ss) & (d + 1 >= block) & (rate > 0)
            qty = np.where(need, np.ceil(ss + review_days * rate + dem[:, d] - stock), 0)
            planned[:, d] = qty
            stock = np.clip(stock + qty - dem[:, d], 0, None)
            proj[:, d] = np.round(stock, 1)

        items, locs_ = idx.get_level_values(0), idx.get_level_values(1)
        rows, n = [], 0
        for i, d in zip(*np.nonzero(planned)):
            n += 1
            arrival = as_of + pd.Timedelta(days=int(d) + 1)
            order = max(as_of, arrival - pd.Timedelta(days=int(lt[i])))
            loc = locs_[i]
            rows.append({"plan_order_id": f"PO-{n:06d}", "item_id": items[i], "location_id": loc,
                         "source_id": "VENDOR" if loc in dcs else parent.get(loc), "order_date": order,
                         "arrival_date": arrival, "qty": int(planned[i, d]),
                         "status": "firm" if order <= as_of + pd.Timedelta(days=1) else "planned"})
        orders = pd.DataFrame(rows, columns=["plan_order_id", "item_id", "location_id", "source_id", "order_date",
                                             "arrival_date", "qty", "status"])
        days = pd.date_range(as_of + pd.Timedelta(days=1), periods=horizon, freq="D")
        projection = pd.DataFrame({
            "date": np.tile(days.values, len(idx)),
            "item_id": np.repeat(items.values, horizon),
            "location_id": np.repeat(locs_.values, horizon),
            "projected_on_hand": proj.ravel(),
            "planned_receipts": (rec + planned).ravel(),
            "planned_demand": dem.round(2).ravel(),
        })
        return orders, projection

    def _record(self, rule: str, item: str, loc: str, note: str) -> None:
        self.planted.append({"rule": rule, "item_id": item, "location_id": loc, "note": note})


SETTINGS_FILE = "_generator_settings.json"
#: Bump when the generator adds or changes columns, so existing synthetic folders are rebuilt.
DATA_VERSION = 5  # 3: items.department; 4: replenishment plan orders + plan projection; 5: item validity


def generator_settings(cfg: SyntheticConfig) -> str:
    """The settings the CSVs were built from; when they change (e.g. a new id format) the data is rebuilt."""
    import json

    settings = cfg.model_dump(mode="json", exclude={"path", "regenerate"})
    settings["data_version"] = DATA_VERSION
    return json.dumps(settings, sort_keys=True)


class CsvDataSource(DataSource):
    """Reads one CSV per table from a folder (items.csv, locations.csv, sales_history.csv, ...)."""

    name = "csv"

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._tables: dict[str, pd.DataFrame] = {}
        missing = [t.value for t in TableName
                   if t not in OPTIONAL_TABLES and not (self.path / f"{t.value}.csv").exists()]
        if missing:
            raise FileNotFoundError(f"{self.path}: missing {', '.join(m + '.csv' for m in missing)}")
        self._present = {t for t in TableName if (self.path / f"{t.value}.csv").exists()}
        self._load()

    def has_table(self, table) -> bool:
        return TableName(table) in self._present

    def _load(self) -> None:
        for table in TableName:
            if table not in self._present:  # optional file left out: empty table, checks that need it are skipped
                self._tables[table.value] = self.empty_table(table)
                continue
            df = pd.read_csv(self.path / f"{table.value}.csv", dtype={c: str for c in ID_COLUMNS})
            self._tables[table.value] = self.normalise(table, df)
        self.fill_origin(self._tables[TableName.IN_TRANSIT.value], self._tables[TableName.LOCATIONS.value])

    def as_of_date(self) -> date:
        return self._tables["inventory_snapshot"].snapshot_date.max().date()

    def fetch(self, table, filters: Filters | None = None, date_from=None, date_to=None) -> pd.DataFrame:
        table = TableName(table)
        df = self._tables[table.value]
        mask = pd.Series(True, index=df.index)
        for col, values in (filters or {}).items():
            values = list(values) if values is not None else None
            if values:
                mask &= df[col].isin(values)
        date_col = DATE_COLUMNS.get(table)
        if date_col not in df.columns:  # optional date column absent (e.g. one safety stock row per location)
            date_col = None
        if date_col and date_from is not None:
            mask &= df[date_col] >= pd.Timestamp(date_from)
        if date_col and date_to is not None:
            mask &= df[date_col] <= pd.Timestamp(date_to)
        return df[mask].copy()


class SyntheticDataSource(CsvDataSource):
    """Generated test data: built on first use (and when generator settings change), then read as CSV."""

    name = "synthetic"

    def __init__(self, cfg: SyntheticConfig):
        self.cfg = cfg
        path = Path(cfg.path)
        if cfg.regenerate or not (path / "items.csv").exists() or self._settings_changed(path):
            SyntheticDataGenerator(cfg).write(path)
        (path / f"{ANSWER_KEY}.csv").unlink(missing_ok=True)
        super().__init__(path)

    def _settings_changed(self, path: Path) -> bool:
        """True when the folder was generated with different settings. A folder without our settings
        file is someone's own data and is never overwritten."""
        f = path / SETTINGS_FILE
        changed = f.exists() and f.read_text(encoding="utf-8") != generator_settings(self.cfg)
        if changed:
            log.info("synthetic data settings changed; rebuilding %s", path)
        return changed
