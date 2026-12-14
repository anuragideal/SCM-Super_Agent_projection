import pytest

from scm_agents.mcp_server.gateway import MCPToolGateway, ToolError


async def test_gateway_lists_and_calls_tools(config, source):
    async with MCPToolGateway.from_config(config, source) as gw:
        tools = await gw.list_tools()
        assert {"get_inventory_position", "get_safety_stock_position", "get_forecast_accuracy",
                "get_in_transit_shipments"} <= set(tools)
        out = await gw.call("get_inventory_position", {"level": "item_dc", "item_ids": ["SKU-0001"]})
        assert out["count"] == 3 and out["as_of"] == "2026-12-14"
        overdue = await gw.call("get_in_transit_shipments", {"overdue_only": True})
        assert overdue["count"] > 0


async def test_gateway_errors(config, source):
    gw = MCPToolGateway.from_config(config, source)
    with pytest.raises(ToolError):
        await gw.call("get_data_health")  # not connected
    async with gw:
        with pytest.raises(Exception):
            await gw.call("get_inventory_position", {"level": "bogus"})
