"""Supervisor: service plan wiring and restart policy (no real processes)."""

import asyncio

from scm_agents.config import load_config
from scm_agents.supervisor import Supervisor


def _sup(tmp_path, **sup):
    overrides = {"supervisor": {"log_dir": str(tmp_path / "logs"), **sup}}
    return Supervisor(load_config(overrides=overrides), passthrough=["--config", "x.yaml"])


async def test_plan_wires_every_service_over_http_and_a2a(tmp_path):
    sup = _sup(tmp_path)
    names = [s.name for s in sup.services]
    assert names == ["mcp", "inventory", "safety_stock", "forecast", "sourcing", "super_agent", "web"]
    assert [s.stage for s in sup.services] == [0, 1, 1, 1, 1, 2, 3]
    for s in sup.services:
        assert s.args[s.args.index("--config") + 1] == "x.yaml"
        assert "mcp.transport=http" in s.args
        assert "agents.inventory.mode=a2a" in s.args
    assert sup.services[0].health_url.endswith("/mcp")
    assert sup.services[1].health_url.endswith("/.well-known/agent-card.json")
    await sup._http.aclose()


async def test_restart_backoff_and_give_up(tmp_path, monkeypatch):
    sup = _sup(tmp_path, restart_backoff_initial_seconds=0.01, restart_backoff_max_seconds=0.03,
               max_restarts=3, restart_window_seconds=300)
    spawned = []

    async def fake_spawn(svc):
        spawned.append(svc.name)

    async def fake_wait(svc):
        return True

    monkeypatch.setattr(sup, "_spawn", fake_spawn)
    monkeypatch.setattr(sup, "_wait_healthy", fake_wait)
    svc = sup.services[1]
    backoffs = []
    for _ in range(4):
        await sup._restart(svc, "exited")
        backoffs.append(svc.backoff)
    assert spawned == ["inventory"] * 3
    assert backoffs[:3] == [0.01, 0.02, 0.03]  # doubles, capped at max
    assert svc.state == "failed"
    await sup._http.aclose()
