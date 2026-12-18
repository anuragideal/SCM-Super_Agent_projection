"""Browser UI: a chatbot in front of the super agent, the leadership dashboard and service status.

The web server holds no agent logic. Questions go to the super agent over A2A, exactly like any other
client, so the UI keeps working while the supervisor restarts agents behind it.

    GET  /                 chat page
    POST /api/ask          {"question": str, "use_llm": bool, "level": str|null} -> answer + findings
    GET  /api/status       health of every service
    GET  /api/info         settings the page needs (LLM on/off, model, example questions)
    GET  /dashboard        leadership dashboard (cached; ?refresh=1 rebuilds it)
    GET  /api/health       liveness for the supervisor
"""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import Any

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.routing import Route

from scm_agents.config import AppConfig
from scm_agents.core.models import AgentRequest, Level

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"


def service_urls(cfg: AppConfig) -> list[tuple[str, str]]:
    """(name, health url) for every service the UI depends on."""
    out = [("data server (MCP)", f"http://{cfg.mcp.host}:{cfg.mcp.port}/mcp")]
    for name, a in cfg.enabled_agents().items():
        url = (a.url or f"http://{a.host}:{a.port}").rstrip("/")
        out.append((name, f"{url}/.well-known/agent-card.json"))
    o = cfg.orchestrator
    out.append(("super_agent", f"http://{o.host}:{o.port}/.well-known/agent-card.json"))
    return out


class WebApp:
    def __init__(self, cfg: AppConfig, super_agent=None, runtime_factory=None):
        """``super_agent`` is anything with ``async run(AgentRequest) -> AgentResponse`` (default: the
        super agent over A2A). ``runtime_factory`` builds an AgentRuntime for the dashboard."""
        self.cfg = cfg
        if super_agent is None:
            from scm_agents.a2a_layer.client import RemoteA2AAgent

            o = cfg.orchestrator
            super_agent = RemoteA2AAgent("super_agent", f"http://{o.host}:{o.port}")
        self.super_agent = super_agent
        self.runtime_factory = runtime_factory or self._default_runtime
        self._dash: tuple[float, bool, str] | None = None
        self._dash_lock = asyncio.Lock()
        self._net: tuple[float, dict[str, Any]] | None = None
        self._net_lock = asyncio.Lock()
        self._http = httpx.AsyncClient(timeout=3)

    def _default_runtime(self):
        from scm_agents.core.runtime import AgentRuntime

        return AgentRuntime(self.cfg)

    # ------------------------------------------------------------------ handlers
    async def index(self, request: Request) -> HTMLResponse:
        return HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"))

    async def health(self, request: Request) -> JSONResponse:
        return JSONResponse({"ok": True})

    async def info(self, request: Request) -> JSONResponse:
        llm = self.cfg.llm
        return JSONResponse({
            "llm_enabled": bool(llm.enabled),
            "llm": f"{llm.provider}:{llm.model}" if llm.enabled else None,
            "examples": self.cfg.web.example_questions,
            "agents": list(self.cfg.enabled_agents()),
            "levels": [lv.value for lv in Level],
            "data_source": self.cfg.data_source.type,
        })

    async def status(self, request: Request) -> JSONResponse:
        async def check(name: str, url: str) -> dict[str, Any]:
            try:
                r = await self._http.get(url)
                ok = r.status_code < 500 if "/mcp" in url else r.status_code == 200
            except httpx.HTTPError:
                ok = False
            return {"name": name, "ok": ok, "url": url}

        results = await asyncio.gather(*(check(n, u) for n, u in service_urls(self.cfg)))
        return JSONResponse({"services": list(results)})

    async def ask(self, request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Send JSON: {\"question\": \"...\"}"}, status_code=400)
        question = str(body.get("question") or "").strip()
        if not question:
            return JSONResponse({"error": "Type a question first."}, status_code=400)
        use_llm = bool(body.get("use_llm", True)) and self.cfg.llm.enabled
        req = AgentRequest(question=question, reason_with_llm=use_llm)
        if body.get("level"):
            try:
                req.level = Level(body["level"])
            except ValueError:
                return JSONResponse({"error": f"Unknown level {body['level']}"}, status_code=400)
        started = time.monotonic()
        try:
            resp = await self.super_agent.run(req)
        except Exception as exc:  # super agent down or restarting
            log.warning("ask failed: %s", exc)
            return JSONResponse({"error": "The super agent did not answer. It may be restarting; try again in a "
                                          f"few seconds. ({type(exc).__name__}: {exc})"}, status_code=503)
        out = resp.model_dump(mode="json")
        out["seconds"] = round(time.monotonic() - started, 1)
        out["used_llm"] = use_llm
        out["counts_by_severity"] = resp.counts_by_severity()
        by_agent: dict[str, int] = {}
        for a in resp.anomalies:
            by_agent[a.agent] = by_agent.get(a.agent, 0) + 1
        out["counts_by_agent"] = by_agent
        return JSONResponse(out)

    async def dashboard(self, request: Request) -> HTMLResponse:
        refresh = request.query_params.get("refresh") == "1"
        use_llm = self.cfg.llm.enabled and request.query_params.get("llm", "0") == "1"
        async with self._dash_lock:
            cached = self._dash
            fresh = cached and time.monotonic() - cached[0] < self.cfg.web.dashboard_cache_seconds
            if refresh or not fresh or cached[1] != use_llm:
                try:
                    self._dash = (time.monotonic(), use_llm, await self._build_dashboard(use_llm))
                except Exception as exc:
                    log.exception("dashboard failed")
                    return HTMLResponse(f"<p style='font-family:sans-serif;padding:24px'>The dashboard could not be "
                                        f"built: {type(exc).__name__}: {exc}. Check that every service is up and "
                                        f"press Refresh.</p>", status_code=503)
        return HTMLResponse(self._dash[2])

    async def network(self, request: Request) -> JSONResponse:
        """Stock status of every DC and store with region and coordinates, for the map."""
        from scm_agents.reporting.network import build_network

        refresh = request.query_params.get("refresh") == "1"
        async with self._net_lock:
            cached = self._net
            if refresh or not cached or time.monotonic() - cached[0] >= self.cfg.web.dashboard_cache_seconds:
                try:
                    async with self.runtime_factory() as rt:
                        self._net = (time.monotonic(), await build_network(rt, self.cfg))
                except Exception as exc:
                    log.exception("network map failed")
                    return JSONResponse({"error": f"The map data could not be built: {type(exc).__name__}: {exc}. "
                                                  "Check that every service is up and press Refresh."}, status_code=503)
        return JSONResponse(self._net[1])

    async def us_map(self, request: Request) -> FileResponse:
        return FileResponse(STATIC / "us-states.json", media_type="application/json",
                            headers={"Cache-Control": "max-age=86400"})

    async def _build_dashboard(self, use_llm: bool) -> str:
        from scm_agents.core.llm import build_chat_model
        from scm_agents.reporting.html import render_leadership_html
        from scm_agents.reporting.snapshot import build_snapshot, executive_summary, llm_executive_summary

        async with self.runtime_factory() as rt:
            snap = await build_snapshot(rt, reason_with_llm=use_llm)
        summary = executive_summary(snap)
        if use_llm:
            try:
                summary = await llm_executive_summary(build_chat_model(self.cfg.llm), snap)
            except Exception as exc:
                snap["errors"].append(f"summary llm: {type(exc).__name__}: {exc}")
        return render_leadership_html(snap, summary)

    async def aclose(self) -> None:
        await self._http.aclose()
        close = getattr(self.super_agent, "aclose", None)
        if close:
            await close()

    def asgi(self) -> Starlette:
        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def lifespan(app):
            yield
            await self.aclose()

        return Starlette(routes=[
            Route("/", self.index),
            Route("/api/health", self.health),
            Route("/api/info", self.info),
            Route("/api/status", self.status),
            Route("/api/ask", self.ask, methods=["POST"]),
            Route("/dashboard", self.dashboard),
            Route("/api/network", self.network),
            Route("/static/us-states.json", self.us_map),
        ], lifespan=lifespan)


def build_web_app(cfg: AppConfig, **kwargs) -> Starlette:
    return WebApp(cfg, **kwargs).asgi()
