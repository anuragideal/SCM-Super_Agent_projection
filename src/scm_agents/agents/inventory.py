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


_PLAN_COLUMNS = ("plan_orders_loaded", "blocked_plan_orders", "blocked_plan_qty", "plan_order_qty_horizon", "next_plan_order_id", "next_plan_order_date",
                 "next_plan_order_arrival_day", "next_plan_order_qty", "with_plan_stockout_day",
                 "with_plan_stockout_date", "with_plan_units_short", "plan_covers_stockout", "plan_projection_loaded",
                 "plan_projection_stockout_day", "plan_projection_stockout_date", "plan_projection_min_on_hand",
                 "plan_projection_at_our_stockout")


def _flag(row, col: str) -> bool:
    v = row.get(col)
    return bool(v) if v is not None and not (isinstance(v, float) and pd.isna(v)) else False


def _plan_order_text(row) -> str:
    if pd.isna(row.get("next_plan_order_arrival_day")):
        return "no planned order"
    return (f"planned order {row.get('next_plan_order_id') or ''} of {row.next_plan_order_qty:.0f} units "
            f"arrives day {int(row.next_plan_order_arrival_day)}, to be placed {row.get('next_plan_order_date')}")


@register_rule("projected_stockout")
class ProjectedStockoutRule(AnomalyRule):
    """In stock today, but stock on hand plus shipments already moving will not cover forecast demand.

    Flags the item-location when the projected stockout day falls within the replenishment lead time plus a
    review buffer, i.e. soon enough that someone has to act now. Escalates to critical when the stockout
    comes before a normal order placed today could arrive.

    When replenishment plan orders are loaded, the same walk is repeated with the planned orders counted.
    If the plan covers the gap, the alert drops to ``plan_covered_severity`` (the planned order still has
    to be released on time); ``report_when_plan_covers: false`` hides those rows instead.
    """

    description = "Will run out within lead time + buffer unless someone acts"
    default_params = {"review_buffer_days": 2, "min_units_short": 1, "default_lead_time_days": 3,
                      "plan_covered_severity": "medium", "report_when_plan_covers": True}
    metric_columns = ("location_type", "on_hand", "allocated", "in_transit_qty", "overdue_in_transit_qty",
                      "safety_stock_units", "lead_time_days", "avg_daily_demand", "days_of_supply",
                      "horizon_days", "forecast_demand_horizon", "receipts_horizon", "projected_stockout_day",
                      "projected_stockout_date", "projected_units_short", "projected_below_ss_day", "next_receipt_day",
                      "can_recover_with_new_order", *_PLAN_COLUMNS)

    def required_columns(self):
        return {"projected_stockout_day", "projected_units_short"}

    def _lt(self, df):
        return df.lead_time_days.fillna(self.params["default_lead_time_days"])

    def condition(self, df):
        p = self.params
        in_stock = (df.on_hand - df.allocated) > 0
        mask = (in_stock & df.projected_stockout_day.notna()
                & (df.projected_stockout_day <= self._lt(df) + p["review_buffer_days"])
                & (df.projected_units_short >= p["min_units_short"]))
        if not p["report_when_plan_covers"] and "plan_covers_stockout" in df.columns:
            mask &= ~df.plan_covers_stockout.fillna(False).astype(bool)
        return mask

    def severity_for(self, row):
        if _flag(row, "plan_covers_stockout"):
            return Severity(self.params["plan_covered_severity"])
        lt = row.lead_time_days if pd.notna(row.lead_time_days) else self.params["default_lead_time_days"]
        return Severity.CRITICAL if row.projected_stockout_day <= lt else self.severity

    def message(self, row):
        nxt = (f"next shipment arrives day {int(row.next_receipt_day)}" if pd.notna(row.next_receipt_day)
               else "no shipment on the way")
        text = (f"Projected to run out in {int(row.projected_stockout_day)} days ({row.projected_stockout_date}), "
                f"about {row.projected_units_short:.0f} units short over the next {int(row.horizon_days)} days; {nxt}.")
        if _flag(row, "plan_covers_stockout"):
            text += f" The replenishment plan covers it: {_plan_order_text(row)}."
        elif _flag(row, "plan_orders_loaded") and pd.notna(row.get("with_plan_stockout_day")):
            text += (f" The replenishment plan does not cover it: even with planned orders it runs out on day "
                     f"{int(row.with_plan_stockout_day)} ({row.get('with_plan_stockout_date')}); {_plan_order_text(row)}.")
        if (row.get("blocked_plan_orders") or 0) > 0:
            text += (f" {int(row.blocked_plan_orders)} planned order(s) for {row.blocked_plan_qty:.0f} units are not "
                     "counted: the item has lost its validity or sourcing, so they can't be placed.")
        return text

    def fallback_reason(self, row):
        lt = row.lead_time_days if pd.notna(row.lead_time_days) else self.params["default_lead_time_days"]
        if _flag(row, "plan_covers_stockout"):
            return ("Stock on hand plus shipments already moving run out, but the replenishment plan already has "
                    "an order that lands in time.",
                    f"Make sure planned order {row.get('next_plan_order_id') or ''} is released on "
                    f"{row.get('next_plan_order_date')} and ships on time.")
        gap = _flag(row, "plan_orders_loaded") and pd.notna(row.get("with_plan_stockout_day"))
        if row.projected_stockout_day <= lt:
            return ("Stock on hand plus shipments already moving will not last until a new order could arrive "
                    f"(lead time {lt:.0f} days)" + ("; the replenishment plan has no order in time either." if gap else "."),
                    "Expedite the open shipment or transfer stock from the DC / a nearby store now."
                    if pd.notna(row.next_receipt_day) else
                    "Transfer stock from the DC or a nearby store now; nothing is on the way.")
        if gap:
            return ("Committed supply runs out shortly after the lead time and the replenishment plan's orders land "
                    "too late or are too small.",
                    "Pull in or increase the planned order (or place one today) so it lands before the stockout date.")
        return ("Committed supply runs out shortly after the lead time; no order covers the gap yet.",
                "Place a replenishment order today so it lands before the projected stockout date.")


@register_rule("plan_projected_stockout")
class PlanProjectedStockoutRule(AnomalyRule):
    """The replenishment plan's own projection reaches zero stock soon, while the item is in stock today.

    The plan itself expects an empty shelf: its orders are capped (pack size, vendor capacity, order
    constraints), placed too late, or missing. Window: lead time + ``review_buffer_days``.
    """

    description = "Replenishment plan itself projects zero stock within lead time + buffer"
    default_params = {"review_buffer_days": 2, "default_lead_time_days": 3}
    metric_columns = ("location_type", "on_hand", "allocated", "in_transit_qty", "safety_stock_units",
                      "lead_time_days", "avg_daily_demand", "projected_stockout_day", *_PLAN_COLUMNS)

    def required_columns(self):
        return {"plan_projection_stockout_day"}

    def condition(self, df):
        lt = df.lead_time_days.fillna(self.params["default_lead_time_days"])
        in_stock = (df.on_hand - df.allocated) > 0
        return (in_stock & df.plan_projection_stockout_day.notna()
                & (df.plan_projection_stockout_day <= lt + self.params["review_buffer_days"]))

    def message(self, row):
        return (f"The replenishment plan projects zero stock on day {int(row.plan_projection_stockout_day)} "
                f"({row.plan_projection_stockout_date}); {_plan_order_text(row)}.")

    def fallback_reason(self, row):
        return ("The plan itself expects to run out: its orders are missing, placed too late, or capped by order "
                "constraints (pack size, minimums, vendor capacity).",
                "Pull in or increase the planned order, or transfer stock from the DC / a nearby store.")


@register_rule("plan_projection_mismatch")
class PlanProjectionMismatchRule(AnomalyRule):
    """Our projection runs out (planned orders counted) while the plan's projection still shows stock that day.

    A big gap means the plan was built on different inputs: stale on hand, a lower forecast, or shipments
    it expects that are not actually moving. Fires when the plan shows at least ``min_units`` units and at
    least ``min_days_of_demand`` days of demand on our stockout day.
    """

    description = "Plan projection shows stock where our projection runs out"
    default_params = {"min_units": 5, "min_days_of_demand": 1.0}
    metric_columns = ("location_type", "on_hand", "allocated", "in_transit_qty", "avg_daily_demand",
                      "projected_stockout_day", "receipts_horizon", *_PLAN_COLUMNS)

    def required_columns(self):
        return {"plan_projection_at_our_stockout", "with_plan_stockout_day"}

    def condition(self, df):
        p = self.params
        shown = df.plan_projection_at_our_stockout
        return (df.with_plan_stockout_day.notna() & shown.notna() & (shown >= p["min_units"])
                & (shown >= p["min_days_of_demand"] * df.avg_daily_demand.fillna(0)))

    def message(self, row):
        return (f"We run out on day {int(row.with_plan_stockout_day)} ({row.with_plan_stockout_date}) even with the "
                f"planned orders, but the replenishment plan shows {row.plan_projection_at_our_stockout:.0f} units "
                f"that day.")

    def fallback_reason(self, row):
        return ("The plan was built on different inputs than today's: stale on hand, a lower forecast, or "
                "shipments it expects that are not in transit.",
                "Re-run the replenishment plan with today's on hand and in-transit, then check the forecast it uses.")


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
        "with_plan_* repeat the walk counting replenishment plan orders (plan_covers_stockout = the plan fixes it); "
        "plan_projection_* come from the plan's own projected on hand. "
        "peer_agent_findings (if present) come from the safety stock, "
        "forecast and sourcing agents for the same item-locations; use them to separate planning causes from "
        "execution causes and from orders missed while the item was not valid."
    )
    suppressed_by = {
        "stockout": ["negative_on_hand"],
        "low_days_of_supply": ["negative_on_hand", "stockout", "stockout_with_inbound", "projected_stockout"],
    }
    peer_triggers = {
        "stockout": ["safety_stock", "forecast", "sourcing"],
        "stockout_with_inbound": ["safety_stock", "sourcing"],
        "projected_stockout": ["safety_stock", "forecast", "sourcing"],
        "plan_projected_stockout": ["safety_stock", "sourcing"],
        "plan_projection_mismatch": ["forecast"],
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
        "with_plan_stockout_date": ("stockout with plan orders", "text"),
        "next_plan_order_date": ("next plan order placed", "text"),
        "next_plan_order_qty": ("next plan order qty", "num"),
        "plan_projection_min_on_hand": ("plan projection lowest stock", "num"),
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
