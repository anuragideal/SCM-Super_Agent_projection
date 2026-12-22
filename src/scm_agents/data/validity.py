"""Item validity and sourcing: which item-locations can be replenished, day by day.

Two optional tables feed this:

* ``validity_items``  - the start file: a mostly static list of items to watch.
* ``item_validity``   - daily status per item (and location): is the item valid, is its sourcing active.

An item-location can be *ordered* on a day when it is valid **and** its sourcing is active. A **drop** is a
run of days on which it can't be ordered. Items that drop for 2-3 days and come back miss the orders of
those days, so the shelf runs empty about one lead time later, often after the status looks fine again.
:class:`ValidityTracker` finds the drops and :meth:`ValidityTracker.position` puts them next to the stock
projection.
"""

from __future__ import annotations

from datetime import timedelta
from statistics import median
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from scm_agents.core.models import Level
from scm_agents.data.base import TableName

if TYPE_CHECKING:
    from scm_agents.data.views import SupplyChainViews

EVERYWHERE = ""          # location key of a status row without a location: it applies to every location
_SIGNALS = ("is_valid", "sourcing_active", "can_order")
_KEYS = ["item_id", "location_id"]


def find_drops(days: np.ndarray) -> list[tuple[int, int]]:
    """Runs of 0 in a 0/1 day array (NaN = not known yet), as (first, last) positions, both inclusive.

    A run that starts on the first known day and has ended is left out: we never saw the item active before
    it, so it is an item being set up, not one that lost its status."""
    known = np.flatnonzero(~np.isnan(days))
    if not len(known):
        return []
    off = np.concatenate([[False], days == 0, [False]])
    edges = np.flatnonzero(off[1:] != off[:-1])
    runs = [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]
    return [(a, b) for a, b in runs if a > known[0] or b == len(days) - 1]


class ValidityTracker:
    def __init__(self, views: "SupplyChainViews"):
        self.v = views
        self.m = views.m

    @property
    def loaded(self) -> bool:
        return self.v.source.has_table(TableName.ITEM_VALIDITY)

    def watchlist(self) -> list[str] | None:
        """Items of the start file, or None (watch every item) when there is no start file."""
        if not self.v.source.has_table(TableName.VALIDITY_ITEMS):
            return None
        ids = self.v.source.fetch(TableName.VALIDITY_ITEMS).item_id.dropna().str.strip()
        return sorted(set(ids[ids != ""])) or None

    # ------------------------------------------------------------------ daily history
    def _history(self, item_ids: list[str] | None) -> dict[str, pd.DataFrame]:
        """Per signal: one row per (item, location) of the status table, one column per lookback day (last = today)."""
        m, as_of = self.m, self.v.as_of
        raw = self.v.source.fetch(
            TableName.ITEM_VALIDITY, {"item_id": item_ids},
            date_from=as_of - timedelta(days=m.validity_lookback_days + m.validity_carry_days - 1), date_to=as_of)
        raw = raw[raw.is_valid.notna()].copy()
        if "location_id" not in raw.columns:
            raw["location_id"] = EVERYWHERE
        raw["location_id"] = raw.location_id.fillna(EVERYWHERE)
        if "sourcing_active" not in raw.columns:
            raw["sourcing_active"] = np.nan
        raw["sourcing_active"] = raw.sourcing_active.astype(float)
        # no sourcing information = judged on validity alone
        raw["can_order"] = raw.is_valid * raw.sourcing_active.fillna(1.0)
        raw["date"] = raw.date.dt.normalize()
        # several rows for one day (e.g. one per vendor): one source that works is enough
        daily = raw.groupby([*_KEYS, "date"])[list(_SIGNALS)].max()
        feed_days = set(raw.date)
        every_day = pd.date_range(as_of - timedelta(days=m.validity_lookback_days + m.validity_carry_days - 1), as_of)
        out = {}
        for signal in _SIGNALS:
            wide = daily[signal].unstack("date").reindex(columns=every_day)
            if m.validity_missing_day == "lost" and signal != "sourcing_active":
                wide = wide.apply(lambda col: col.fillna(0.0) if col.name in feed_days else col)
            out[signal] = wide.ffill(axis=1).iloc[:, -m.validity_lookback_days:]
        return out

    def _pairs(self, level: Level, keys: pd.DataFrame, feed: pd.MultiIndex) -> pd.DataFrame:
        """Link each output row (``row`` = position in ``keys``) to the status rows that apply to it.

        Store and DC rows use the first of: the location's own status, an item-wide status (no location),
        and for stores the status at the DC that serves them. A repl group is linked to all its WMT items."""
        if keys.empty:
            return pd.DataFrame(columns=["row", "member", "pos", "source"])
        members = self.v.group_members()
        # at the DC a WMT item stands for itself; a repl group row stands for its WMT items (or its own status rows)
        expanded = [(n, m, loc) for n, (i, loc) in enumerate(zip(keys.item_id, keys.location_id))
                    for m in [i, *members.get(i, [])]]
        p = pd.DataFrame(expanded, columns=["row", "member", "location_id"])
        if level == Level.ITEM:
            rows = pd.DataFrame({"member": feed.get_level_values(0), "pos": np.arange(len(feed))})
            p = p.drop(columns="location_id").merge(rows, on="member", how="inner")
            return p.assign(source="network")
        dc = p.location_id.map(self.v._store_to_dc())

        def at(locations) -> np.ndarray:
            return feed.get_indexer(pd.MultiIndex.from_arrays([p.member, locations]))

        own, wide, parent = at(p.location_id), at(np.full(len(p), EVERYWHERE)), at(dc.fillna("?"))
        p["pos"] = np.select([own >= 0, wide >= 0, parent >= 0], [own, wide, parent], -1)
        p["source"] = np.select([own >= 0, wide >= 0, parent >= 0], ["location", "item", "dc"], "none")
        return p

    # ------------------------------------------------------------------ status per item-location
    def status(self, level: Level, keys: pd.DataFrame, item_ids: list[str] | None = None) -> pd.DataFrame:
        """Status today and drop history for each (item_id, location_id) row of ``keys``, in the same order."""
        keys = keys[_KEYS].reset_index(drop=True)
        hist = self._history(self.v._related_ids(item_ids))
        feed = hist["can_order"].index
        pairs = self._pairs(level, keys, feed)
        if self.m.validity_missing_day == "lost":
            # an item we watch that is nowhere in the status table: not valid. (A repl group number itself is
            # normally absent, so only its WMT items count.)
            groups = set(self.v.group_members())
            pairs = pairs[(pairs.pos >= 0) | ~pairs.member.isin(groups)]
            absent = 0.0
        else:
            pairs = pairs[pairs.pos >= 0]
            absent = np.nan
        n_days = self.m.validity_lookback_days
        grids: dict[str, np.ndarray] = {}
        for signal, wide in hist.items():
            rows = np.full((len(pairs), n_days), absent if signal != "sourcing_active" else np.nan)
            hit = pairs.pos.to_numpy(dtype=int) >= 0
            rows[hit] = wide.to_numpy(dtype=float)[pairs.pos.to_numpy(dtype=int)[hit]]
            best = pd.DataFrame(rows).groupby(pairs.row.to_numpy()).max()  # any WMT item that works is enough
            grids[signal] = best.reindex(range(len(keys))).to_numpy(dtype=float)
        source = pairs.groupby("row").source.first().reindex(range(len(keys)))

        rows = [self._describe(*(grids[s][n] for s in _SIGNALS)) for n in range(len(keys))]
        out = pd.concat([keys, pd.DataFrame(rows, columns=list(self._describe(*[np.full(n_days, np.nan)] * 3)))], axis=1)
        out["validity_from"] = source.to_numpy()
        if level == Level.ITEM:
            today = pd.DataFrame({"row": pairs.row.to_numpy(),
                                  "location": feed.get_level_values(1)[pairs.pos.clip(lower=0).to_numpy(dtype=int)]
                                  if len(feed) else EVERYWHERE,
                                  "ok": hist["can_order"].iloc[:, -1].to_numpy()[pairs.pos.to_numpy(dtype=int)]
                                  if len(feed) else 0.0})
            per_loc = today.groupby(["row", "location"]).ok.max()
            out["locations_tracked"] = per_loc.groupby("row").count().reindex(range(len(keys))).fillna(0).to_numpy()
            out["locations_lost"] = (per_loc == 0).groupby("row").sum().reindex(range(len(keys))).fillna(0).to_numpy()
        return out

    def _signal_status(self, days: np.ndarray) -> tuple[str, list[tuple[int, int]]]:
        drops = find_drops(days)
        if np.isnan(days[-1]):
            return "no_data", drops
        if days[-1] == 0:
            return "lost", drops
        if drops and (len(days) - 1) - (drops[-1][1] + 1) <= self.m.validity_regained_days:
            return "regained", drops
        return "active", drops

    def _describe(self, valid: np.ndarray, sourcing: np.ndarray, can_order: np.ndarray) -> dict[str, Any]:
        m, last = self.m, len(can_order) - 1
        day = lambda pos: (self.v.as_of - timedelta(days=last - pos)).isoformat()  # noqa: E731
        status, drops = self._signal_status(can_order)
        r: dict[str, Any] = {
            "supply_status": status,
            "validity_status": self._signal_status(valid)[0],
            "sourcing_status": self._signal_status(sourcing)[0],
            "drops_in_lookback": len(drops),
            "short_drops_in_lookback": sum(b - a + 1 <= m.validity_short_drop_days for a, b in drops),
            "intermittent": len(drops) >= m.validity_intermittent_drops,
            "last_drop_start": None, "last_drop_days": np.nan, "days_since_drop_start": np.nan,
            "drop_cause": None, "regained_date": None, "days_since_regained": np.nan, "longest_drop_days": np.nan,
            "typical_drop_days": float(m.validity_assumed_drop_days), "expected_regain_day": np.nan,
            "_drops": [(day(a), day(b)) for a, b in drops],
        }
        if not drops:
            return r
        lengths = [b - a + 1 for a, b in drops]
        closed = [n for n, (_, b) in zip(lengths, drops) if b < last]
        if closed:
            r["typical_drop_days"] = float(median(closed))
        a, b = drops[-1]
        causes = [name for name, s in (("validity", valid), ("sourcing", sourcing)) if (s[a:b + 1] == 0).any()]
        r.update(last_drop_start=day(a), last_drop_days=float(lengths[-1]), days_since_drop_start=float(last - a),
                 drop_cause=" and ".join(causes) or None, longest_drop_days=float(max(lengths)))
        if status == "lost":
            # a short drop is expected back after its usual length; a longer one is not assumed to come back
            if lengths[-1] <= m.validity_short_drop_days:
                r["expected_regain_day"] = float(max(np.ceil(r["typical_drop_days"]) - lengths[-1] + 1, 1))
        else:
            r.update(regained_date=day(b + 1), days_since_regained=float(last - b - 1))
        return r

    # ------------------------------------------------------------------ with the stock projection
    def position(self, level: Level, item_ids: list[str] | None = None, location_ids: list[str] | None = None,
                 horizon_days: int | None = None) -> pd.DataFrame:
        """Validity / sourcing status next to stock, the projection and the earliest day new supply can land.

        ``recovery_day`` = first day an order can be placed again (today when it can be ordered now) + lead
        time. Stock has to last until then. Broad questions cover the start file's items; an item named in
        the question is answered even when it isn't on the list."""
        if not self.loaded:
            return pd.DataFrame()
        level = Level(level)
        item_ids = item_ids or self.watchlist()
        proj = self.v.projected_stockouts(level, item_ids, location_ids, horizon_days)
        if proj.empty:
            return proj
        st = self.status(level, proj, item_ids)
        out = pd.concat([proj.reset_index(drop=True), st.drop(columns=_KEYS)], axis=1)
        out["available"] = (out.on_hand - out.allocated).clip(lower=0)
        lost = out.supply_status == "lost"
        from_dc = (out.validity_from == "dc").to_numpy(dtype=bool)

        # a store judged by its DC's status can still be supplied from the DC's own stock
        lead = out.lead_time_days.fillna(self.m.validity_default_lead_time_days)
        out["supply_exposed"] = True
        if from_dc.any():
            dc = self._dc_stock(out, item_ids)
            out["dc_available"] = np.where(from_dc, dc.available, np.nan)
            out.loc[from_dc, "supply_exposed"] = (dc.available < out.projected_units_short.clip(lower=1))[from_dc]
            lead = lead + np.where(from_dc, dc.lead_time_days, 0)
        out["recovery_lead_time_days"] = lead
        out["recovery_day"] = np.where(lost, out.expected_regain_day + lead, lead)  # NaN: no return expected
        out["stockout_day_after_drop"] = np.where(out.plan_orders_loaded, out.with_plan_stockout_day,
                                                  out.projected_stockout_day)
        days = out.stockout_day_after_drop
        out["stockout_date_after_drop"] = [
            (self.v.as_of + timedelta(days=int(d))).isoformat() if pd.notna(d) else None for d in days]
        out["extra_buffer_units"] = np.ceil(out.longest_drop_days * out.avg_daily_demand.fillna(0))
        out["other_items_orderable"] = self._alternatives(level, out, item_ids)
        out["drops_followed_by_stockout"] = self._past_stockouts(level, out, item_ids)
        return out.drop(columns=["_drops"])

    def _dc_stock(self, out: pd.DataFrame, item_ids) -> pd.DataFrame:
        """Available stock and lead time at each store row's DC (all WMT items of a repl group added up)."""
        stores = self.v._store_to_dc()
        dcs = sorted({d for d in stores.values() if d})
        flt = {"item_id": self.v._related_ids(item_ids), "location_id": dcs}
        snap = self.v.source.fetch(TableName.INVENTORY_SNAPSHOT, flt, date_from=self.v.as_of, date_to=self.v.as_of)
        snap = snap.assign(item_id=self.v.to_group(snap.item_id), available=(snap.on_hand - snap.allocated).clip(lower=0))
        ss, _ = self.v.safety_stock(flt)
        ss = ss.assign(item_id=self.v.to_group(ss.item_id))
        idx = pd.MultiIndex.from_arrays([out.item_id, out.location_id.map(stores)])
        return pd.DataFrame({
            "available": snap.groupby(_KEYS).available.sum().reindex(idx).fillna(0).to_numpy(dtype=float),
            "lead_time_days": ss.groupby(_KEYS).lead_time_days.max().reindex(idx).fillna(0).to_numpy(dtype=float)})

    def _alternatives(self, level: Level, out: pd.DataFrame, item_ids) -> list[str | None]:
        """DC rows are per WMT item: other WMT items of the same repl group that can be ordered at that DC."""
        if level != Level.ITEM_DC or not self.v.grouped:
            return [None] * len(out)
        g, members = self.v.item_groups(), self.v.group_members()
        need = [(i, loc) for i, loc, s in zip(out.item_id, out.location_id, out.supply_status)
                if s == "lost" and i in g]
        others = pd.DataFrame([(m, loc) for i, loc in need for m in members[g[i]] if m != i],
                              columns=_KEYS).drop_duplicates()
        if others.empty:
            return [None] * len(out)
        st = self.status(level, others, item_ids)
        ok = {(r.item_id, r.location_id) for r in st.itertuples() if r.supply_status in ("active", "regained")}
        wanted = set(need)
        return [", ".join(m for m in members[g[i]] if m != i and (m, loc) in ok) or None
                if (i, loc) in wanted else None for i, loc in zip(out.item_id, out.location_id)]

    def _past_stockouts(self, level: Level, out: pd.DataFrame, item_ids) -> list[float]:
        """How many of a row's drops were followed by an empty shelf, when the snapshot table keeps past days.

        Counts a drop when the location was at zero on any day from the drop's start until the first order
        after it could land, and was not already at zero the day before. NaN when there is no stock history."""
        none = [np.nan] * len(out)
        rows = out[out.drops_in_lookback > 0]
        if level == Level.ITEM or rows.empty:
            return none
        snap = self.v.source.fetch(
            TableName.INVENTORY_SNAPSHOT,
            {"item_id": self.v._related_ids(sorted(set(rows.item_id))), "location_id": sorted(set(rows.location_id))},
            date_from=self.v.as_of - timedelta(days=self.m.validity_lookback_days), date_to=self.v.as_of)
        if snap.snapshot_date.nunique() < 2:
            return none
        snap = self.v._roll(snap, TableName.INVENTORY_SNAPSHOT)
        by_pair = {k: dict(zip(d.snapshot_date.dt.strftime("%Y-%m-%d"), d.on_hand <= 0))
                   for k, d in snap.groupby(_KEYS)}
        result = none
        for n, r in zip(np.flatnonzero(out.drops_in_lookback > 0), rows.itertuples(index=False)):
            empty = by_pair.get((r.item_id, r.location_id), {})
            count = 0
            for start, end in out["_drops"].iloc[n]:
                first = pd.Timestamp(start)
                until = pd.Timestamp(end) + pd.Timedelta(days=1 + float(out.recovery_lead_time_days.iloc[n]))
                before = (first - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
                days = pd.date_range(first, until).strftime("%Y-%m-%d")
                count += not empty.get(before, False) and any(empty.get(d, False) for d in days)
            result[n] = float(count)
        return result
