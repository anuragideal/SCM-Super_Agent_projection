"""Sourcing agent: item validity and sourcing drops, and the out-of-stocks they cause."""

from __future__ import annotations

from typing import Any

import pandas as pd

from scm_agents.core.base_agent import AgentState, BaseAgent
from scm_agents.core.models import AgentRequest, Level, Severity, SkillSpec
from scm_agents.core.rules import AnomalyRule, register_rule

_COLS = ("location_type", "supply_status", "validity_status", "sourcing_status", "validity_from", "intermittent",
         "drops_in_lookback", "short_drops_in_lookback", "last_drop_start", "last_drop_days", "drop_cause",
         "regained_date", "days_since_regained", "typical_drop_days", "longest_drop_days", "expected_regain_day",
         "recovery_day", "recovery_lead_time_days", "on_hand", "allocated", "in_transit_qty", "avg_daily_demand",
         "days_of_supply", "projected_stockout_day", "stockout_day_after_drop", "stockout_date_after_drop",
         "projected_units_short", "next_receipt_day", "blocked_plan_orders", "blocked_plan_qty",
         "other_items_orderable", "dc_available", "drops_followed_by_stockout", "extra_buffer_units",
         "locations_tracked", "locations_lost")


def _has(value: Any) -> bool:
    return value is not None and not pd.isna(value)


def _days(n: float) -> str:
    return f"{int(n)} day" + ("" if int(n) == 1 else "s")


def _what(row) -> str:
    """'validity', 'sourcing' or both: what was lost in the latest drop."""
    return str(row.drop_cause) if _has(row.drop_cause) else "validity"


def _where(row) -> str:
    return " at its DC" if row.get("validity_from") == "dc" else ""


def _status_text(row) -> str:
    what = _what(row).capitalize()
    if row.supply_status == "lost":
        return f"{what} lost{_where(row)} since {row.last_drop_start} ({_days(row.last_drop_days)} so far)"
    return (f"{what} was lost{_where(row)} for {_days(row.last_drop_days)} from {row.last_drop_start} and came back "
            f"on {row.regained_date}")


def _blocked_text(row) -> str:
    n = row.get("blocked_plan_orders") or 0
    return f" {int(n)} planned order(s) for {row.blocked_plan_qty:.0f} units can't be placed meanwhile." if n > 0 else ""


class _DropRule(AnomalyRule):
    metric_columns = _COLS

    def required_columns(self):
        return {"supply_status", "recovery_day", "stockout_day_after_drop"}

    def recent_drop(self, df: pd.DataFrame) -> pd.Series:
        """Lost now, or back for so short a time that the first order placed since may not have landed yet."""
        lost = df.supply_status == "lost"
        gap = df.days_since_regained <= df.recovery_lead_time_days + self.params["review_buffer_days"]
        return (lost | gap) & df.supply_exposed.astype(bool)


@register_rule("stockout_after_validity_drop")
class StockoutAfterValidityDropRule(_DropRule):
    """Out of stock now, and the item is (or until recently was) not orderable.

    Orders missed during a drop would have landed from drop start + lead time until the day it came back +
    lead time, so the shelf can be empty while the status already looks fine again."""

    description = "Out of stock during or shortly after a validity / sourcing drop"
    default_params = {"min_daily_demand": 0.5, "review_buffer_days": 2}

    def condition(self, df):
        return ((df.available <= 0) & (df.avg_daily_demand >= self.params["min_daily_demand"]) & self.recent_drop(df))

    def _caused(self, row) -> bool:
        return row.days_since_drop_start >= row.recovery_lead_time_days

    def message(self, row):
        nxt = (f"The next shipment arrives day {int(row.next_receipt_day)}." if _has(row.next_receipt_day)
               else "Nothing is on the way.")
        return f"Out of stock. {_status_text(row)}. {nxt}{_blocked_text(row)}"

    def fallback_reason(self, row):
        lead = _days(row.recovery_lead_time_days)
        if self._caused(row):
            cause = (f"Orders could not be placed while the {_what(row)} was lost, so the deliveries due about now "
                     f"(lead time {lead}) are missing.")
        else:
            cause = (f"The shelf is empty and the {_what(row)} drop delays the refill. The drop is more recent than the "
                     f"lead time ({lead}), so it probably did not start the out-of-stock by itself.")
        if row.supply_status == "lost":
            return cause, f"Get the {_what(row)} restored now and transfer stock meanwhile, because no order can be placed."
        return cause, "Check that an order was placed after it came back, expedite it, or transfer stock."


@register_rule("validity_drop_stockout_risk")
class ValidityDropRiskRule(_DropRule):
    """In stock, but stock runs out before supply can recover from a drop.

    Supply recovers on: day it can be ordered again + lead time. For a short drop the return is expected after
    the item's usual drop length; a longer loss has no expected return, so any stockout in the horizon counts."""

    description = "Will run out before supply recovers from a validity / sourcing drop"
    default_params = {"min_units_short": 1, "review_buffer_days": 2}

    def condition(self, df):
        out_in_time = df.stockout_day_after_drop.notna() & (
            df.recovery_day.isna() | (df.stockout_day_after_drop <= df.recovery_day))
        return ((df.available > 0) & out_in_time & (df.projected_units_short >= self.params["min_units_short"])
                & self.recent_drop(df))

    def severity_for(self, row):
        urgent = row.stockout_day_after_drop <= row.recovery_lead_time_days
        if _has(row.other_items_orderable):  # another WMT item of the repl group can fill the shelf
            return Severity.HIGH if urgent else Severity.MEDIUM
        return Severity.CRITICAL if urgent else self.severity

    def message(self, row):
        if _has(row.recovery_day):
            when = f"new stock can't land before day {int(row.recovery_day)}"
            if row.supply_status == "lost":
                when += f" (expected back in {_days(row.expected_regain_day)}, plus lead time)"
        else:
            when = "it has been lost too long to expect it back by itself"
        text = (f"{_status_text(row)}. Stock runs out on day {int(row.stockout_day_after_drop)} "
                f"({row.stockout_date_after_drop}) and {when}.{_blocked_text(row)}")
        if _has(row.other_items_orderable):
            text += f" Other items of the repl group that can be ordered here: {row.other_items_orderable}."
        return text

    def fallback_reason(self, row):
        cause = f"Orders are missed while the {_what(row)} is lost, and the stock left does not bridge the gap."
        if row.supply_status != "lost":
            cause = (f"Orders were missed while the {_what(row)} was lost. It is back, but an order placed today lands "
                     "too late.")
        if _has(row.other_items_orderable):
            return cause, f"Order the other items of the repl group ({row.other_items_orderable}) to cover the gap."
        if row.supply_status == "lost":
            return cause, f"Get the {_what(row)} restored before the stockout date and line up a transfer as backup."
        return cause, "Place or expedite an order today and transfer stock to bridge the gap."


@register_rule("intermittent_sourcing")
class IntermittentSourcingRule(_DropRule):
    description = "Validity / sourcing keeps dropping and coming back"

    def condition(self, df):
        return df.intermittent.astype(bool)

    def message(self, row):
        state = "lost right now" if row.supply_status == "lost" else "active right now"
        text = (f"{_what(row).capitalize()} dropped {int(row.drops_in_lookback)} times recently{_where(row)} "
                f"(usually {_days(round(row.typical_drop_days))}, longest {_days(row.longest_drop_days)}); {state}.")
        if _has(row.get("drops_followed_by_stockout")):
            text += (f" {int(row.drops_followed_by_stockout)} of the {int(row.drops_in_lookback)} drops were followed "
                     "by an out-of-stock.")
        return text

    def fallback_reason(self, row):
        return ("The item's set-up or its source is unstable: it switches off and on again without a lasting fix.",
                f"Find out what switches it off (item set-up, vendor agreement, source assignment). Until it is fixed, "
                f"about {row.extra_buffer_units:.0f} extra units would cover its longest drop.")


@register_rule("sourcing_lost")
class SourcingLostRule(_DropRule):
    description = "Can't be ordered today (validity or sourcing lost)"
    default_params = {"short_drop_severity": "low"}

    def condition(self, df):
        return df.supply_status == "lost"

    def severity_for(self, row):
        return Severity(self.params["short_drop_severity"]) if _has(row.expected_regain_day) else self.severity

    def message(self, row):
        text = f"{_status_text(row)}."
        if _has(row.get("locations_lost")) and row.locations_tracked > 1:
            text += f" Lost at all {int(row.locations_tracked)} locations."
        return text + _blocked_text(row)

    def fallback_reason(self, row):
        if _has(row.expected_regain_day):
            return (f"Short drop. If it follows the usual pattern it is back in {_days(row.expected_regain_day)}.",
                    "Watch it. Act if it is not back by then.")
        return ("Lost for longer than a usual short drop, so it may not come back by itself.",
                "Ask the item set-up / sourcing team to restore it, or confirm that the item is being discontinued.")


class SourcingAgent(BaseAgent):
    agent_type = "sourcing"
    description = ("Tracks whether items are valid and their sourcing is active, lost, regained or intermittent, and "
                   "finds out-of-stocks caused by short validity drops.")
    skills = [
        SkillSpec(id="validity_drops", name="Validity and sourcing drops",
                  description="Current validity / sourcing status, recent drops, and stockouts caused by orders missed "
                              "during a drop, at item, item_store or item_dc level.",
                  tags=["validity", "sourcing", "out of stock", "intermittent"],
                  examples=["Which items lost validity?", "Is sourcing active for item 1003 at DC 901?"]),
    ]
    domain_context = (
        "supply_status combines validity and sourcing: lost = can't be ordered today, regained = came back recently, "
        "active = no recent drop. A drop is a run of days on which the item could not be ordered. Orders missed during "
        "a drop leave a hole in deliveries one lead time later, so a stockout can appear after the status is back. "
        "recovery_day = first day an order can be placed again + lead time (empty = no return expected). "
        "validity_from: location = this location's own status, item = status without a location, dc = status of the "
        "DC that serves the store. Day numbers count from today."
    )
    suppressed_by = {
        "sourcing_lost": ["stockout_after_validity_drop", "validity_drop_stockout_risk"],
    }
    peer_triggers = {
        "stockout_after_validity_drop": ["safety_stock"],
        "validity_drop_stockout_risk": ["safety_stock"],
    }
    position_columns = {
        "supply_status": ("supply status", "text"),
        "validity_status": ("validity", "text"),
        "sourcing_status": ("sourcing", "text"),
        "drops_in_lookback": ("recent drops", "num"),
        "last_drop_start": ("last drop started", "text"),
        "last_drop_days": ("last drop days", "num"),
        "regained_date": ("regained on", "text"),
        "on_hand": ("on hand", "num"),
        "stockout_date_after_drop": ("projected stockout", "text"),
    }

    async def fetch(self, request: AgentRequest, level: Level) -> tuple[pd.DataFrame, dict[str, Any]]:
        df, meta = await self.call_tool_df(
            "get_item_validity", level=level.value, item_ids=request.item_ids, location_ids=request.location_ids,
            horizon_days=self.params.get("projection_horizon_days"),
        )
        return df, {"data_as_of": meta.get("as_of"), "validity_loaded": meta.get("validity_loaded", False)}

    async def _node_report(self, state: AgentState) -> AgentState:
        ctx = state.get("context", {})
        if ctx.get("validity_loaded") is False:
            return {"summary": f"{self.name}: no item validity data is loaded (item_validity), so validity drops were "
                               "not checked."}
        records = state.get("records") or []
        unknown = sum(r.get("supply_status") == "no_data" for r in records)
        if not unknown:
            return await super()._node_report(state)
        head = state.get("summary") or f"{self.name}: no anomalies found for this scope."
        return {"summary": f"{head}\n{unknown} of {len(records)} rows have no validity status in the data."}
