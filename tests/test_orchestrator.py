from scm_agents.data.base import TableName
from scm_agents.core.models import Level
from scm_agents.core.runtime import AgentRuntime
from scm_agents.orchestrator.super_agent import AgentTask, RoutingPlan

from .conftest import StubChat


async def test_keyword_routing_and_levels(config, source):
    async with AgentRuntime(config, source=source) as rt:
        sa = rt.super_agent
        out = await sa.ask("Which stores are out of stock or below safety stock for item 1003?", reason_with_llm=False)
        assert out["routing"] == "keyword"
        assert {t["agent"] for t in out["plan"]} == {"inventory", "safety_stock", "sourcing"}
        assert out["plan"][0]["item_ids"] == ["1003"] and out["plan"][0]["level"] == "item_store"

        out = await sa.ask("forecast accuracy at the DC level", reason_with_llm=False)
        assert [t["agent"] for t in out["plan"]] == ["forecast"] and out["plan"][0]["level"] == "item_dc"

        out = await sa.ask("anything I should worry about?", reason_with_llm=False)
        assert len(out["plan"]) == 4  # no keyword -> every agent

        out = await sa.ask("check item 1001", reason_with_llm=False, params={"agents": ["forecast"]})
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
        out = await rt.super_agent.ask("inventory problems at DC 901")
    assert out["routing"] == "keyword" and out["answer"] and out["errors"]


def test_id_extraction_from_plain_wording(config):
    from scm_agents.orchestrator.super_agent import SuperAgent

    sa = SuperAgent(config, {})
    assert sa.extract_ids("what is the stock level item 953 at store 1") == {"items": ["953"], "stores": ["1"], "dcs": [], "departments": []}
    assert sa.extract_ids("Items 1001, 1002 and 1003 at stores 4 & 5")["items"] == ["1001", "1002", "1003"]
    assert sa.extract_ids("Items 1001, 1002 and 1003 at stores 4 & 5")["stores"] == ["4", "5"]
    assert sa.extract_ids("why are stores served by DC 901 out of stock") == {"items": [], "stores": [], "dcs": ["901"], "departments": []}
    assert sa.extract_ids("top 10 items at warehouse #903")["dcs"] == ["903"]
    assert sa.extract_ids("top 10 items at warehouse #903")["items"] == []
    assert sa.extract_ids("is repl group 500 out of stock at store 1")["items"] == ["500"]
    assert sa.extract_ids("WMT item 689796875 and replenishment group 12 at DC 901")["items"] == ["689796875", "12"]


async def test_unknown_ids_are_reported_not_scanned(config, source):
    async with AgentRuntime(config, source=source) as rt:
        out = await rt.super_agent.ask("what is the stock level item 953 at store 1", reason_with_llm=False)
        assert [t["agent"] for t in out["plan"]] == ["inventory"]
        assert out["answer"].startswith("Item 953 is not in the data")
        assert out["results"]["inventory"]["anomalies"] == []
        assert out["results"]["inventory"]["records_analyzed"] == 0

        out = await rt.super_agent.ask("stock level of items 1003 and 999 at store 1", reason_with_llm=False)
        assert out["answer"].startswith("Item 999 is not in the data")
        inv = out["results"]["inventory"]
        assert inv["records_analyzed"] == 1 and inv["stats"]["not_found"] == {"items": ["999"]}


async def test_stock_level_question_returns_current_position(config, source):
    async with AgentRuntime(config, source=source) as rt:
        out = await rt.super_agent.ask("What is the stock level of item 1003 at store 1?", reason_with_llm=False)
        pos = out["results"]["inventory"]["stats"]["positions"]
        assert len(pos) == 1 and pos[0]["item_id"] == "1003" and pos[0]["location_id"] == "1"
        assert pos[0]["location_type"] == "store" and "on_hand" in pos[0]
        assert pos[0]["chamber"] in {"Ambient", "Chilled", "Frozen"}          # from the item file
        cols = [c for c, _ in out["results"]["inventory"]["stats"]["position_columns"]]
        assert cols[:2] == ["department", "chamber"] and "on_hand" in cols
        assert f"chamber {pos[0]['chamber']}, on hand" in out["answer"]
        # broad questions don't dump positions
        out = await rt.super_agent.ask("inventory problems at DC 901", reason_with_llm=False)
        assert "positions" not in out["results"]["inventory"]["stats"]


async def test_question_by_department(config, source):
    items = source.fetch(TableName.ITEMS)
    dept = sorted(items.department)[0]
    dept_items = set(items[items.department == dept].item_id)
    async with AgentRuntime(config, source=source) as rt:
        assert rt.super_agent.extract_ids("stock for dept 30 and 31")["departments"] == ["30", "31"]
        out = await rt.super_agent.ask(f"What is the stock level for department {dept} at store 1?", reason_with_llm=False)
        inv = out["results"]["inventory"]
        pos = inv["stats"].get("positions") or []
        assert pos and {p["item_id"] for p in pos} <= dept_items and all(p["department"] == dept for p in pos)
        assert {a["item_id"] for a in inv["anomalies"]} <= dept_items
        out = await rt.super_agent.ask("out of stock in department 999", reason_with_llm=False)
        assert "Department 999 is not in the data" in out["answer"] and not out["results"]["inventory"]["anomalies"]
