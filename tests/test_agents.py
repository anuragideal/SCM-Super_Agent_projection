"""End-to-end through MCP: agents must find the anomalies planted in the synthetic data."""

from scm_agents.core.models import AgentRequest, Level
from scm_agents.core.runtime import AgentRuntime


def _recall(resp, planted, rule, detected_rule=None):
    want = {(r.item_id, r.location_id) for r in planted[planted.rule == rule].itertuples()}
    got = {(a.item_id, a.location_id) for a in resp.anomalies if a.rule == (detected_rule or rule)}
    return len(want & got) / len(want) if want else 1.0


async def _run(config, source, agent, request):
    # the runtime is entered and exited inside the test's own task (anyio cancel scopes require it)
    async with AgentRuntime(config, source=source) as rt:
        return await rt.agents[agent].run(request)


async def test_inventory_store_level_recall(config, source, planted):
    resp = await _run(config, source, "inventory", AgentRequest(level=Level.ITEM_STORE))
    assert resp.records_analyzed == 720
    for rule in ["negative_on_hand", "stockout_with_inbound", "stockout", "overdue_in_transit", "overstock",
                 "projected_stockout",
                 "phantom_inventory"]:
        assert _recall(resp, planted, rule) >= 0.8, rule
    assert all(a.reasoned_by == "rule" and a.root_cause for a in resp.anomalies)


async def test_inventory_dc_imbalance(config, source, planted):
    resp = await _run(config, source, "inventory", AgentRequest(level=Level.ITEM_DC))
    assert _recall(resp, planted, "dc_store_imbalance") >= 0.5
    assert "safety_stock" in resp.stats["peers_consulted"]


async def test_safety_stock_and_forecast_recall(config, source, planted):
    ss = await _run(config, source, "safety_stock", AgentRequest(level=Level.ITEM_STORE))
    assert _recall(ss, planted, "safety_stock_too_low") >= 0.8
    assert _recall(ss, planted, "safety_stock_too_high") >= 0.8
    fc = await _run(config, source, "forecast", AgentRequest(level=Level.ITEM_STORE))
    assert _recall(fc, planted, "forecast_bias") >= 0.7
    assert _recall(fc, planted, "demand_spike") >= 0.8


async def test_filters_and_peers(config, source):
    resp = await _run(config, source, "inventory",
                      AgentRequest(level=Level.ITEM_STORE, item_ids=["1001"], location_ids=["1", "2"]))
    assert resp.records_analyzed == 2
    alone = await _run(config, source, "inventory", AgentRequest(level=Level.ITEM_STORE, params={"consult_peers": False}))
    assert alone.stats["peers_consulted"] == []


async def test_stockout_suppressed_by_negative_on_hand(config, source):
    resp = await _run(config, source, "inventory", AgentRequest(level=Level.ITEM_STORE))
    neg = {(a.item_id, a.location_id) for a in resp.anomalies if a.rule == "negative_on_hand"}
    out = {(a.item_id, a.location_id) for a in resp.anomalies if a.rule == "stockout"}
    assert neg and not (neg & out)


async def test_item_level_has_no_safety_stock_noise(config, source):
    resp = await _run(config, source, "safety_stock", AgentRequest(level=Level.ITEM))
    assert resp.anomalies == []


async def test_inventory_finds_dc_stockouts(config, source, planted):
    resp = await _run(config, source, "inventory", AgentRequest(level=Level.ITEM_DC))
    want = planted[planted.rule == "dc_stockout"]
    assert len(want)
    found = {(a.item_id, a.location_id) for a in resp.anomalies if a.rule in ("stockout", "stockout_with_inbound")}
    assert all((r.item_id, r.location_id) in found for r in want.itertuples())
