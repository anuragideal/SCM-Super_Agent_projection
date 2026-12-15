"""Forecast agent: bias, error and demand spikes versus forecast."""

from __future__ import annotations

from typing import Any

import pandas as pd

from scm_agents.core.base_agent import BaseAgent
from scm_agents.core.models import AgentRequest, Level, SkillSpec
from scm_agents.core.rules import AnomalyRule, register_rule

_COLS = ("actual_units", "forecast_units", "bias_pct", "wape", "recent_daily_units", "recent_daily_forecast",
         "baseline_daily_units", "spike_ratio", "next_28d_forecast")


@register_rule("forecast_bias")
class ForecastBiasRule(AnomalyRule):
    description = "Forecast consistently above or below actuals"
    default_params = {"max_abs_bias_pct": 0.35, "min_actual_units": 40}
    metric_columns = _COLS

    def condition(self, df):
        p = self.params
        return (df.bias_pct.abs() > p["max_abs_bias_pct"]) & (df.actual_units >= p["min_actual_units"])

    def message(self, row):
        direction = "over" if row.bias_pct > 0 else "under"
        return f"Forecast {direction}-forecasts by {abs(row.bias_pct):.0%} over the lookback window."

    def fallback_reason(self, row):
        if row.bias_pct > 0:
            return ("Forecast still carries an old uplift (promo, seasonality) or demand shifted down.",
                    "Remove the stale uplift / re-baseline the forecast; watch for overstock.")
        return ("Demand grew (new trend, promo, competitor out of stock) and the forecast has not caught up.",
                "Re-baseline the forecast upward and check upcoming replenishment for shortages.")


@register_rule("forecast_error")
class ForecastErrorRule(AnomalyRule):
    description = "Forecast error (WAPE) too high"
    default_params = {"max_wape": 1.0, "min_actual_units": 40}
    metric_columns = _COLS

    def condition(self, df):
        p = self.params
        return (df.wape > p["max_wape"]) & (df.actual_units >= p["min_actual_units"])

    def message(self, row):
        return f"Forecast WAPE is {row.wape:.0%}."

    def fallback_reason(self, row):
        return ("Volatile or intermittent demand the model does not capture.",
                "Review model choice for this item-location; consider higher safety stock meanwhile.")


@register_rule("demand_spike")
class DemandSpikeRule(AnomalyRule):
    description = "Recent demand far above baseline"
    default_params = {"min_ratio": 2.0, "min_recent_units": 10}
    metric_columns = _COLS + ("recent_units_total",)

    def condition(self, df):
        p = self.params
        return (df.spike_ratio >= p["min_ratio"]) & (df.recent_units_total >= p["min_recent_units"])

    def message(self, row):
        return (f"Last-week demand is {row.spike_ratio:.1f}x the baseline "
                f"({row.recent_daily_units:.1f}/day vs {row.baseline_daily_units:.1f}/day).")

    def fallback_reason(self, row):
        return ("Unplanned promotion, local event, or competitor stockout driving a spike.",
                "Confirm the driver with merchandising; adjust the short-term forecast and replenishment.")


class ForecastAgent(BaseAgent):
    agent_type = "forecast"
    description = "Measures forecast accuracy and bias, and detects demand spikes against the forecast."
    skills = [
        SkillSpec(id="forecast_health", name="Forecast health check",
                  description="Bias, WAPE and demand spikes at item, item_store or item_dc level.",
                  tags=["forecast", "demand", "bias", "accuracy", "spike"],
                  examples=["Which items are over-forecast?", "Any demand spikes at DC 901 stores?"]),
    ]
    domain_context = (
        "bias_pct = (forecast - actual) / actual over the lookback (positive = over-forecast). wape = sum|f-a| / "
        "sum a. spike_ratio = average daily units over the last 7 days / previous 28 days."
    )

    position_columns = {
        "next_28d_forecast": ("forecast next 28 days", "num"),
        "recent_daily_units": ("sold per day (last 7 days)", "num"),
        "recent_daily_forecast": ("forecast per day (last 7 days)", "num"),
        "wape": ("forecast error (WAPE)", "pct"),
        "bias_pct": ("bias", "pct"),
    }

    async def fetch(self, request: AgentRequest, level: Level) -> tuple[pd.DataFrame, dict[str, Any]]:
        df, meta = await self.call_tool_df(
            "get_forecast_accuracy", level=level.value, item_ids=request.item_ids, location_ids=request.location_ids
        )
        return df, {"data_as_of": meta.get("as_of")}
