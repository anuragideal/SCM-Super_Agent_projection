"""Inventory agent: on-hand and in-transit health at item, item-store and item-DC level."""

from __future__ import annotations

from typing import Any

import pandas as pd

from scm_agents.core.base_agent import BaseAgent
from scm_agents.core.models import AgentRequest, Level, Severity, SkillSpec
from scm_agents.core.rules import AnomalyRule, register_rule

_COMMON = ("location_type", "on_hand", "in_transit_qty", "overdue_in_transit_qty", "max_days_overdue",
           "allocated", "on_order", "avg_daily_demand", "hist_avg_daily_demand", "safety_stock_units",
           "days_of_supply", "days_of_supply_incl_transit")


# ----------------------------------------------------------------------------- rules
@register_rule("negative_on_hand")
class NegativeOnHandRule(AnomalyRule):
    description = "On-hand below zero"
    metric_columns = _COMMON

    def condition(self, df):
        return df.on_hand < 0

    def message(self, row):
        return f"On-hand is negative ({int(row.on_hand)} units)."

    def fallback_reason(self, row):
        return ("Sales or transfers were posted before the receipt, or a shrink/adjustment posting error.",
                "Run a cycle count and correct the receipt/adjustment postings for this item-location.")


@register_rule("stockout_with_inbound")
class StockoutWithInboundRule(AnomalyRule):
    description = "Out of stock while stock is in transit"
    metric_columns = _COMMON

    def condition(self, df):
        return (df.on_hand <= 0) & (df.in_transit_qty > 0)

    def message(self, row):
        return (f"Out of stock with {int(row.in_transit_qty)} units in transit "
                f"({int(row.overdue_in_transit_qty)} overdue).")

    def fallback_reason(self, row):
        late = row.get("overdue_in_transit_qty", 0) > 0
        return ("Replenishment arrived too late" + (" and the shipment is overdue." if late else "."),
                "Expedite the inbound shipment and review the reorder point / lead time.")


@register_rule("stockout")
class StockoutRule(AnomalyRule):
    description = "Out of stock with nothing inbound"
    default_params = {"min_daily_demand": 0.5}
    metric_columns = _COMMON

    def condition(self, df):
        return (df.on_hand <= 0) & (df.in_transit_qty <= 0) & (df.avg_daily_demand >= self.params["min_daily_demand"])

    def message(self, row):
        return f"Out of stock, nothing in transit, demand {row.avg_daily_demand:.1f}/day."

    def fallback_reason(self, row):
        return ("No replenishment triggered (missed order, DC shortage or wrong reorder parameters).",
                "Create an emergency transfer from the DC and check why no order was generated.")


@register_rule("overdue_in_transit")
class OverdueInTransitRule(AnomalyRule):
    description = "In-transit stock past its ETA"
    default_params = {"min_days_overdue": 3}
    metric_columns = _COMMON + ("open_shipments",)

    def condition(self, df):
        return (df.overdue_in_transit_qty > 0) & (df.max_days_overdue >= self.params["min_days_overdue"])

    def message(self, row):
        return (f"{int(row.overdue_in_transit_qty)} units in transit are {int(row.max_days_overdue)} days past ETA.")

    def fallback_reason(self, row):
        return ("Carrier delay, or the shipment was received but the receipt was never posted.",
                "Check carrier tracking / ASN status; if delivered, post the receipt.")


@register_rule("overstock")
class OverstockRule(AnomalyRule):
    description = "Days of supply above maximum"
    default_params = {"max_days_of_supply": 120, "min_on_hand": 20}
    metric_columns = _COMMON

    def condition(self, df):
        return (df.days_of_supply > self.params["max_days_of_supply"]) & (df.on_hand >= self.params["min_on_hand"])

    def message(self, row):
        return f"{row.days_of_supply:.0f} days of supply ({int(row.on_hand)} units on hand)."

    def fallback_reason(self, row):
        return ("Over-ordering or a forecast that was too high relative to actual demand.",
                "Pause replenishment, consider rebalancing to other locations or markdown.")


@register_rule("phantom_inventory")
class PhantomInventoryRule(AnomalyRule):
    description = "System shows stock but nothing sells"
    default_params = {"min_on_hand": 5, "min_historical_daily_demand": 1.0, "min_days_without_sale": 7}
    supported_levels = frozenset({Level.ITEM_STORE})
    metric_columns = _COMMON + ("days_since_last_sale",)

    def condition(self, df):
        p = self.params
        return ((df.on_hand >= p["min_on_hand"])
                & (df.hist_avg_daily_demand >= p["min_historical_daily_demand"])
                & (df.days_since_last_sale >= p["min_days_without_sale"]))

    def message(self, row):
        return (f"No sales for {int(row.days_since_last_sale)} days although {int(row.on_hand)} units are on hand "
                f"(historically {row.hist_avg_daily_demand:.1f}/day).")

    def fallback_reason(self, row):
        return ("Phantom inventory: stock is in the system but not on the shelf (shrink, misplaced or damaged).",
                "Physical count at the store and correct on-hand so replenishment restarts.")


@register_rule("dc_store_imbalance")
class DcStoreImbalanceRule(AnomalyRule):
    description = "DC holds plenty while its stores are below safety stock"
    default_params = {"min_dc_days_of_supply": 45, "min_share_stores_below_ss": 0.5}
    supported_levels = frozenset({Level.ITEM_DC})
    metric_columns = _COMMON + ("child_stores", "child_stores_below_ss", "share_stores_below_ss", "child_store_on_hand")

    def condition(self, df):
        p = self.params
        return (df.days_of_supply >= p["min_dc_days_of_supply"]) & (df.share_stores_below_ss >= p["min_share_stores_below_ss"])

    def message(self, row):
        return (f"DC has {row.days_of_supply:.0f} days of supply while {int(row.child_stores_below_ss)} of "
                f"{int(row.child_stores)} stores are below safety stock.")

    def fallback_reason(self, row):
        return ("Allocation / deployment is holding stock at the DC (allocation hold, wrong store min/max, or "
                "a stalled replenishment run).",
                "Release an allocation to the stores below safety stock and review store min/max parameters.")


@register_rule("projected_stockout")
class ProjectedStockoutRule(AnomalyRule):
    """In stock today, but stock on hand plus shipments already moving will not cover forecast demand.

    Flags the item-location when the projected stockout day falls within the replenishment lead time plus a
    review buffer, i.e. soon enough that someone has to act now. Escalates to critical when the stockout
    comes before a normal order placed today could arrive.
    """

    description = "Will run out within lead time + buffer unless someone acts"
    default_params = {"review_buffer_days": 2, "min_units_short": 1, "default_lead_time_days": 3}
    metric_columns = ("location_type", "on_hand", "allocated", "in_transit_qty", "overdue_in_transit_qty",
                      "safety_stock_units", "lead_time_days", "avg_daily_demand", "days_of_supply",
                      "horizon_days", "forecast_demand_horizon", "receipts_horizon", "projected_stockout_day",
                      "projected_stockout_date", "projected_units_short", "projected_below_ss_day", "next_receipt_day",
                      "can_recover_with_new_order")

    def required_columns(self):
        return {"projected_stockout_day", "projected_units_short"}

    def _lt(self, df):
        return df.lead_time_days.fillna(self.params["default_lead_time_days"])

    def condition(self, df):
        p = self.params
        in_stock = (df.on_hand - df.allocated) > 0
        return (in_stock & df.projected_stockout_day.notna()
                & (df.projected_stockout_day <= self._lt(df) + p["review_buffer_days"])
                & (df.projected_units_short >= p["min_units_short"]))

    def severity_for(self, row):
        lt = row.lead_time_days if pd.notna(row.lead_time_days) else self.params["default_lead_time_days"]
        return Severity.CRITICAL if row.projected_stockout_day <= lt else self.severity

    def message(self, row):
        nxt = (f"next shipment arrives day {int(row.next_receipt_day)}" if pd.notna(row.next_receipt_day)
               else "no shipment on the way")
        return (f"Projected to run out in {int(row.projected_stockout_day)} days ({row.projected_stockout_date}), "
                f"about {row.projected_units_short:.0f} units short over the next {int(row.horizon_days)} days; {nxt}.")

    def fallback_reason(self, row):
        lt = row.lead_time_days if pd.notna(row.lead_time_days) else self.params["default_lead_time_days"]
        if row.projected_stockout_day <= lt:
            return ("Stock on hand plus shipments already moving will not last until a new order could arrive "
                    f"(lead time {lt:.0f} days).",
                    "Expedite the open shipment or transfer stock from the DC / a nearby store now."
                    if pd.notna(row.next_receipt_day) else
                    "Transfer stock from the DC or a nearby store now; nothing is on the way.")
        return ("Committed supply runs out shortly after the lead time; no order covers the gap yet.",
                "Place a replenishment order today so it lands before the projected stockout date.")


# ----------------------------------------------------------------------------- agent
class InventoryAgent(BaseAgent):
    agent_type = "inventory"
    description = ("Monitors on-hand and in-transit inventory at item, item-store and item-DC level and "
                   "explains anomalies such as negative stock, stockouts, overdue shipments, overstock, "
                   "phantom inventory, DC-store imbalances and projected stockouts.")
    skills = [
        SkillSpec(id="inventory_anomalies", name="Inventory anomaly detection",
                  description="Detect and explain on-hand / in-transit anomalies at item, item_store or item_dc level.",
                  tags=["inventory", "on-hand", "in-transit", "stockout", "overstock"],
                  examples=["Why is item 1012 out of stock at store 3?", "Show inventory anomalies at DC level"]),
    ]
    domain_context = (
        "on_hand = physical units; in_transit_qty = open shipments; overdue = past ETA beyond the grace days; "
        "days_of_supply = on_hand / avg daily demand (last 28 days); hist_avg_daily_demand = earlier baseline. "
        "For DC rows, demand is the sum of the stores the DC serves and share_stores_below_ss is the share of "
        "those stores below safety stock. Projection columns: stock each day = stock + arriving shipments - "
        "forecast demand, counting only committed supply; projected_stockout_day is the first day demand cannot "
        "be met, can_recover_with_new_order says whether a normal order placed today lands in time. "
        "peer_agent_findings (if present) come from the safety stock and "
        "forecast agents for the same item-locations; use them to separate planning causes from execution causes."
    )
    suppressed_by = {
        "stockout": ["negative_on_hand"],
        "low_days_of_supply": ["negative_on_hand", "stockout", "stockout_with_inbound", "projected_stockout"],
    }
    peer_triggers = {
        "stockout": ["safety_stock", "forecast"],
        "stockout_with_inbound": ["safety_stock"],
        "projected_stockout": ["safety_stock", "forecast"],
        "overstock": ["forecast"],
        "dc_store_imbalance": ["safety_stock"],
    }

    position_columns = {
        "on_hand": ("on hand", "num"),
        "allocated": ("allocated", "num"),
        "in_transit_qty": ("in transit", "num"),
        "overdue_in_transit_qty": ("overdue in transit", "num"),
        "on_order": ("on order", "num"),
        "safety_stock_units": ("safety stock", "num"),
        "avg_daily_demand": ("avg daily demand", "num"),
        "days_of_supply": ("days of supply", "num"),
        "days_of_supply_incl_transit": ("days of supply incl. in transit", "num"),
        "projected_stockout_date": ("projected stockout", "text"),
    }

    async def fetch(self, request: AgentRequest, level: Level) -> tuple[pd.DataFrame, dict[str, Any]]:
        df, meta = await self.call_tool_df(
            "get_inventory_position", level=level.value, item_ids=request.item_ids, location_ids=request.location_ids
        )
        if self.params.get("project_stockouts", True) and not df.empty:
            proj, _ = await self.call_tool_df(
                "get_projected_stockouts", level=level.value, item_ids=request.item_ids,
                location_ids=request.location_ids, horizon_days=self.params.get("projection_horizon_days"),
            )
            keep = [c for c in proj.columns if c not in df.columns or c in ("item_id", "location_id")]
            df = df.merge(proj[keep], on=["item_id", "location_id"], how="left")
        return df, {"data_as_of": meta.get("as_of")}

    def peer_request_for(self, peer, anomalies, level):
        req = super().peer_request_for(peer, anomalies, level)
        # DC imbalance: the interesting safety stock rows are the starving stores, not the DC
        if any(a.rule == "dc_store_imbalance" for a in anomalies) and level == Level.ITEM_DC:
            req.level = Level.ITEM_STORE
            req.location_ids = None
        return req
