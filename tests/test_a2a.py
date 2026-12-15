"""A2A round trips over an in-memory ASGI transport (no sockets)."""

import httpx

from scm_agents.a2a_layer import RemoteA2AAgent, build_a2a_app, build_agent_card
from scm_agents.core.models import AgentRequest, Level
from scm_agents.core.runtime import AgentRuntime


def _asgi_client(app, base):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=base, timeout=60)


async def test_agent_card(config, source):
    async with AgentRuntime(config, source=source) as rt:
        card = build_agent_card(rt.agents["inventory"], "http://inv.test")
    assert card.name == "inventory" and card.skills[0].id == "inventory_anomalies"
    assert card.supported_interfaces[0].protocol_binding == "JSONRPC"


async def test_remote_agent_round_trip(config, source):
    async with AgentRuntime(config, source=source) as rt:
        app = build_a2a_app(rt.agents["safety_stock"], "http://ss.test")
        remote = RemoteA2AAgent("safety_stock", "http://ss.test", httpx_client=_asgi_client(app, "http://ss.test"))
        resp = await remote.run(AgentRequest(level=Level.ITEM_DC))
        local = await rt.agents["safety_stock"].run(AgentRequest(level=Level.ITEM_DC))
        assert resp.agent == "safety_stock" and resp.records_analyzed == 120
        assert len(resp.anomalies) == len(local.anomalies)
        assert remote.skills_spec()[0].id == "safety_stock_review"
        await remote.aclose()


async def test_peers_and_super_agent_over_a2a(config, source):
    """Inventory consults safety_stock/forecast over A2A, and the super agent reaches all agents over A2A."""
    names = set(config.enabled_agents())
    async with AgentRuntime(config, source=source) as local_rt:
        apps = {n: build_a2a_app(local_rt.agents[n], f"http://{n}.test") for n in names}
        a2a_cfg = config.model_copy(deep=True)
        for n in names:
            a2a_cfg.agents[n].mode = "a2a"
            a2a_cfg.agents[n].url = f"http://{n}.test"
        clients = {n: _asgi_client(apps[n], f"http://{n}.test") for n in names}
        async with AgentRuntime(a2a_cfg, source=source, force_local={"inventory"}, remote_http_clients=clients) as rt:
            assert isinstance(rt.agents["safety_stock"], RemoteA2AAgent)
            inv = await rt.agents["inventory"].run(AgentRequest(level=Level.ITEM_STORE))
            assert {"safety_stock", "forecast"} <= set(inv.stats["peers_consulted"])
            out = await rt.super_agent.ask("forecast bias for stores of DC 902", reason_with_llm=False)
            assert out["plan"][0]["agent"] == "forecast" and out["results"]["forecast"]["records_analyzed"] == 240
