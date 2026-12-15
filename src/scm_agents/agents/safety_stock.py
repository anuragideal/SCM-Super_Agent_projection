"""Safety stock agent: configured vs statistically recommended safety stock and coverage."""

from __future__ import annotations

from typing import Any

import pandas as pd

from scm_agents.core.base_agent import BaseAgent
from scm_agents.core.models import AgentRequest, Level, SkillSpec
from scm_agents.core.rules import AnomalyRule, register_rule

_COLS = ("location_type", "service_level", "safety_stock_units", "recommended_safety_stock",
         "ss_ratio_to_recommended", "lead_time_days", "lead_time_std_days", "mean_daily_demand",
         "std_daily_demand", "on_hand", "in_transit_qty", "coverage_vs_ss", "days_of_supply")
_LOCAL = frozenset({Level.ITEM_STORE, Level.ITEM_DC})  # network sums of SS are not meaningful


@register_rule("below_safety_stock")
class BelowSafetyStockRule(AnomalyRule):
    description = "Inventory position below configured safety stock"
    default_params = {"include_in_transit": True}
    supported_levels = _LOCAL
    metric_columns = _COLS

    def condition(self, df):
        pos = df.on_hand + (df.in_transit_qty if self.params["include_in_transit"] else 0)
        return pos < df.safety_stock_units

    def message(self, row):
        return (f"Inventory position {int(row.on_hand + row.in_transit_qty)} is below safety stock "
                f"{int(row.safety_stock_units)}.")

    def fallback_reason(self, row):
        return ("Demand above plan or late replenishment has eaten into the buffer.",
                "Expedite replenishment; if this repeats, raise the reorder point.")


@register_rule("safety_stock_too_low")
class SafetyStockTooLowRule(AnomalyRule):
    description = "Configured safety stock well below recommended"
    default_params = {"tolerance": 0.30}
    supported_levels = _LOCAL
    metric_columns = _COLS

    def condition(self, df):
        return df.safety_stock_units < df.recommended_safety_stock * (1 - self.params["tolerance"])

    def message(self, row):
        return (f"Safety stock {row.safety_stock_units:.0f} is {row.ss_ratio_to_recommended:.0%} of the recommended "
                f"{row.recommended_safety_stock:.0f} for a {row.service_level:.0%} service level.")

    def fallback_reason(self, row):
        return ("Safety stock parameter is stale: demand variability or lead time grew since it was set.",
                "Update safety stock to the recommended value and review the parameter refresh cadence.")


@register_rule("safety_stock_too_high")
class SafetyStockTooHighRule(AnomalyRule):
    description = "Configured safety stock well above recommended"
    default_params = {"tolerance": 0.50, "min_excess_units": 5}
    supported_levels = _LOCAL
    metric_columns = _COLS

    def condition(self, df):
        p = self.params
        return ((df.safety_stock_units > df.recommended_safety_stock * (1 + p["tolerance"]))
                & ((df.safety_stock_units - df.recommended_safety_stock) >= p["min_excess_units"]))

    def message(self, row):
        return (f"Safety stock {row.safety_stock_units:.0f} is {row.ss_ratio_to_recommended:.1f}x the recommended "
                f"{row.recommended_safety_stock:.0f}.")

    def fallback_reason(self, row):
        return ("Manual override or a parameter set for a past peak that was never reset.",
                "Lower safety stock to the recommended value to release working capital.")


class SafetyStockAgent(BaseAgent):
    agent_type = "safety_stock"
    description = ("Checks whether safety stock parameters fit current demand variability, lead time and "
                   "target service level, and flags locations whose inventory position is below the buffer.")
    skills = [
        SkillSpec(id="safety_stock_review", name="Safety stock review",
                  description="Compare configured vs recommended safety stock and coverage at item_store or item_dc level.",
                  tags=["safety stock", "service level", "buffer", "reorder point"],
                  examples=["Which stores have safety stock set too low?", "Is DC 902 safety stock right for item 1007?"]),
    ]
    domain_context = (
        "recommended_safety_stock = z(service_level) * sqrt(LT * sigma_d^2 + d^2 * sigma_LT^2) using the last 56 "
        "days of demand. ss_ratio_to_recommended < 1 means under-buffered. coverage_vs_ss = (on_hand + in_transit) "
        "/ safety_stock_units."
    )

    position_columns = {
        "safety_stock_units": ("safety stock", "num"),
        "recommended_safety_stock": ("recommended", "num"),
        "service_level": ("service level", "pct"),
        "lead_time_days": ("lead time days", "num"),
        "on_hand": ("on hand", "num"),
        "coverage_vs_ss": ("on hand vs safety stock", "pct"),
    }

    async def fetch(self, request: AgentRequest, level: Level) -> tuple[pd.DataFrame, dict[str, Any]]:
        df, meta = await self.call_tool_df(
            "get_safety_stock_position",
            level=level.value,
            item_ids=request.item_ids,
            location_ids=request.location_ids,
            default_service_level=self.params.get("default_service_level", 0.95),
        )
        return df, {"data_as_of": meta.get("as_of")}
