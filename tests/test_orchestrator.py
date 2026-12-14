from scm_agents.core.models import Level
from scm_agents.core.runtime import AgentRuntime
from scm_agents.orchestrator.super_agent import AgentTask, RoutingPlan

from .conftest import StubChat


async def test_keyword_routing_and_levels(config, source):
    async with AgentRuntime(config, source=source) as rt:
        sa = rt.super_agent
        out = await sa.ask("Which stores are out of stock or below safety stock for SKU-0003?", reason_with_llm=False)
        assert out["routing"] == "keyword"
        assert {t["agent"] for t in out["plan"]} == {"inventory", "safety_stock"}
        assert out["plan"][0]["item_ids"] == ["SKU-0003"] and out["plan"][0]["level"] == "item_store"

        out = await sa.ask("forecast accuracy at the DC level", reason_with_llm=False)
        assert [t["agent"] for t in out["plan"]] == ["forecast"] and out["plan"][0]["level"] == "item_dc"

        out = await sa.ask("anything I should worry about?", reason_with_llm=False)
        assert len(out["plan"]) == 3  # no keyword -> every agent

        out = await sa.ask("check SKU-0001", reason_with_llm=False, params={"agents": ["forecast"]})
        assert out["routing"] == "explicit" and [t["agent"] for t in out["plan"]] == ["forecast"]


async def test_llm_routing_and_synthesis(config, source):
    cfg = config.model_copy(update={"llm": config.llm.model_copy(update={"enabled": True})})
    plan = RoutingPlan(tasks=[AgentTask(agent="inventory", level=Level.ITEM_DC, item_ids=None, location_ids=None),
                              AgentTask(agent="not_an_agent", level=Level.ITEM)])
    chat = StubChat(plan=plan)
    async with AgentRuntime(cfg, source=source, chat_model=chat) as rt:
        out = await rt.super_agent.ask("Where is stock stuck in DCs?")
    assert out["routing"] == "llm" and [t["agent"] for t in out["plan"]] == ["inventory"]
    assert out["answer"].startswith("stub answer")


async def test_llm_failure_degrades_gracefully(config, source):
    cfg = config.model_copy(update={"llm": config.llm.model_copy(update={"enabled": True})})
    async with AgentRuntime(cfg, source=source, chat_model=StubChat(fail=True)) as rt:
        out = await rt.super_agent.ask("inventory problems at DC-01")
    assert out["routing"] == "keyword" and out["answer"] and out["errors"]
