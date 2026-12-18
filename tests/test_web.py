"""Web UI: chat API, info, dashboard and page, with the super agent in-process."""

import httpx

from scm_agents.core.runtime import AgentRuntime
from scm_agents.web.app import WebApp


async def test_web_chat_dashboard_and_page(config, source):
    async with AgentRuntime(config, source=source) as rt:
        web = WebApp(config, super_agent=rt.super_agent, runtime_factory=lambda: AgentRuntime(config, source=source))
        transport = httpx.ASGITransport(app=web.asgi())
        async with httpx.AsyncClient(transport=transport, base_url="http://ui") as c:
            page = await c.get("/")
            assert page.status_code == 200 and "SCM Super Agent" in page.text

            info = (await c.get("/api/info")).json()
            assert info["llm_enabled"] is False and "inventory" in info["agents"]

            r = await c.post("/api/ask", json={"question": "Which items are out of stock at 901 stores?"})
            assert r.status_code == 200
            body = r.json()
            assert body["anomalies"] and body["summary"] and body["used_llm"] is False
            assert sum(body["counts_by_severity"].values()) == len(body["anomalies"])
            assert {t["agent"] for t in body["stats"]["plan"]} >= {"inventory"}

            assert (await c.post("/api/ask", json={"question": " "})).status_code == 400
            assert (await c.post("/api/ask", json={"question": "x", "level": "planet"})).status_code == 400

            dash = await c.get("/dashboard")
            assert dash.status_code == 200 and "<svg" in dash.text

            status = (await c.get("/api/status")).json()["services"]
            assert [s["name"] for s in status][-1] == "super_agent"  # nothing listening in tests -> all down
        await web.aclose()


async def test_web_reports_unreachable_super_agent(config):
    class Down:
        async def run(self, request):
            raise ConnectionError("refused")

    web = WebApp(config, super_agent=Down())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=web.asgi()), base_url="http://ui") as c:
        r = await c.post("/api/ask", json={"question": "stockouts"})
    assert r.status_code == 503 and "restarting" in r.json()["error"]
    await web.aclose()


async def test_stock_map_api(config, source, planted):
    web = WebApp(config, super_agent=object(), runtime_factory=lambda: AgentRuntime(config, source=source))
    transport = httpx.ASGITransport(app=web.asgi())
    async with httpx.AsyncClient(transport=transport, base_url="http://ui") as c:
        geo = await c.get("/static/us-states.json")
        assert geo.status_code == 200 and len(geo.json()["states"]) >= 50
        net = (await c.get("/api/network")).json()
    assert net["regions"] and len(net["dcs"]) == 3
    by_id = {d["location_id"]: d for d in net["dcs"]}
    for r in planted[planted.rule == "dc_stockout"].itertuples():     # a DC out of stock is red
        dc = by_id[r.location_id]
        assert dc["status"] == "red" and dc["out_of_stock"] >= 1
        assert r.item_id in {i["item_id"] for i in dc["problem_items"]}
    dc = net["dcs"][0]
    assert dc["name"].endswith("DC") and dc["latitude"] and dc["stores"]
    assert dc["stores_red"] == sum(s["status"] == "red" for s in dc["stores"])
    assert all(s["status"] in {"red", "amber", "green"} for s in dc["stores"])


def test_classify_thresholds():
    import pandas as pd

    from scm_agents.reporting.network import classify

    rows = pd.DataFrame([
        {"on_hand": 0, "allocated": 0, "avg_daily_demand": 2, "projected_stockout_day": 1, "projected_units_short": 5, "lead_time_days": 4},
        {"on_hand": 5, "allocated": 0, "avg_daily_demand": 2, "projected_stockout_day": 3, "projected_units_short": 5, "lead_time_days": 4},
        {"on_hand": 9, "allocated": 0, "avg_daily_demand": 2, "projected_stockout_day": 5, "projected_units_short": 5, "lead_time_days": 4},
        {"on_hand": 30, "allocated": 0, "avg_daily_demand": 2, "projected_stockout_day": 9, "projected_units_short": 5, "lead_time_days": 4},
        {"on_hand": 0, "allocated": 0, "avg_daily_demand": 0, "projected_stockout_day": None, "projected_units_short": 0, "lead_time_days": 4},
    ])
    params = {"review_buffer_days": 2, "min_units_short": 1, "default_lead_time_days": 3}
    assert list(classify(rows, params).status) == ["out", "critical", "at_risk", "ok", "ok"]
