"""Plug-and-play: a brand-new agent and rule added only through config + class_path."""

import pandas as pd

from scm_agents.config import AgentConfig, RuleConfig
from scm_agents.core.base_agent import BaseAgent
from scm_agents.core.models import AgentRequest, Level, SkillSpec
from scm_agents.core.runtime import AgentRuntime


class InTransitAgent(BaseAgent):
    agent_type = "in_transit"
    description = "Watches open shipments."
    skills = [SkillSpec(id="shipments", name="Shipments", description="Overdue shipment check")]

    async def fetch(self, request, level):
        df, meta = await self.call_tool_df("get_in_transit_shipments", overdue_only=True)
        df["location_id"] = df.get("destination_id")
        return df, meta


async def test_custom_agent_from_config(config, source):
    cfg = config.model_copy(deep=True)
    cfg.agents["in_transit"] = AgentConfig(
        class_path="tests.test_plugins:InTransitAgent",
        params={"default_level": "item_store"},
        rules=[RuleConfig(name="late_5d", type="threshold", severity="high",
                          params={"column": "days_overdue", "op": ">=", "value": 5})],
    )
    async with AgentRuntime(cfg, source=source) as rt:
        assert "in_transit" in rt.agents and "in_transit" in rt.agents["inventory"].peers
        resp = await rt.agents["in_transit"].run(AgentRequest(level=Level.ITEM_STORE))
    assert resp.anomalies and all(a.metrics["days_overdue"] >= 5 for a in resp.anomalies)
