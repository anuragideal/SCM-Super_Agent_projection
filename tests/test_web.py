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

            r = await c.post("/api/ask", json={"question": "Which items are out of stock at DC-01 stores?"})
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
