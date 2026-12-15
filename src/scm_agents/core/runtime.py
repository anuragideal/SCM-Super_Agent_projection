"""Composition root: builds the tool gateway, LLM reasoner, agents (local or remote) and the super agent
from config. This is the only place that knows how the pieces are wired together.

    async with AgentRuntime(config) as rt:
        answer = await rt.super_agent.ask("Why is item 1007 out of stock at store 2?")
"""

from __future__ import annotations

import logging
from typing import Any

from scm_agents.config import AppConfig
from scm_agents.core.base_agent import AgentProtocol, BaseAgent
from scm_agents.core.llm import LLMReasoner
from scm_agents.core.utils import import_from_path
from scm_agents.data.base import DataSource
from scm_agents.mcp_server.gateway import MCPToolGateway, ToolGateway

log = logging.getLogger(__name__)


class AgentRuntime:
    def __init__(
        self,
        config: AppConfig,
        source: DataSource | None = None,
        chat_model: Any | None = None,
        gateway: ToolGateway | None = None,
        force_local: set[str] | None = None,
        remote_http_clients: dict[str, Any] | None = None,
        peers_via_a2a: bool = False,
    ):
        """
        force_local: agent names to build in-process even if config says ``mode: a2a`` (used when this
                     process *is* that agent's A2A server).
        remote_http_clients: optional httpx clients per agent name (tests route A2A over ASGI).
        peers_via_a2a: local agents reach their peers through A2A (each peer's configured url) even when
                       the peer also runs in this process - used by ``serve-all``.
        """
        self.config = config
        self.source = source
        self.chat_model = chat_model
        self.gateway = gateway or MCPToolGateway.from_config(config, source)
        self.force_local = force_local or set()
        self.remote_http_clients = remote_http_clients or {}
        self.peers_via_a2a = peers_via_a2a
        self.agents: dict[str, AgentProtocol] = {}
        self.super_agent = None

    async def __aenter__(self) -> "AgentRuntime":
        await self.gateway.__aenter__()
        self.reasoner = LLMReasoner(self.config.llm, chat_model=self.chat_model)
        self.agents = self.build_agents()
        from scm_agents.orchestrator.super_agent import SuperAgent

        self.super_agent = SuperAgent(self.config, self.agents, chat_model=self.chat_model)
        return self

    async def __aexit__(self, *exc) -> None:
        for agent in list(self.agents.values()) + getattr(self, "_extra_closables", []):
            close = getattr(agent, "aclose", None)
            if close:
                await close()
        await self.gateway.__aexit__(*exc)

    def build_agents(self) -> dict[str, AgentProtocol]:
        import scm_agents.agents  # noqa: F401  (registers built-in rules)
        from scm_agents.a2a_layer.client import RemoteA2AAgent

        agents: dict[str, AgentProtocol] = {}
        for name, cfg in self.config.enabled_agents().items():
            if cfg.mode == "a2a" and name not in self.force_local:
                if not cfg.url:
                    raise ValueError(f"agent {name}: mode a2a needs a url")
                agents[name] = RemoteA2AAgent(name, cfg.url, httpx_client=self.remote_http_clients.get(name))
                continue
            cls = import_from_path(cfg.class_path)
            if not (isinstance(cls, type) and issubclass(cls, BaseAgent)):
                raise TypeError(f"{cfg.class_path} is not a BaseAgent subclass")
            agents[name] = cls(config=cfg, tools=self.gateway, reasoner=self.reasoner, name=name)
        # every local agent can consult every other agent (local call or A2A call)
        remote_peers: dict[str, AgentProtocol] = {}
        if self.peers_via_a2a:
            for name, cfg in self.config.enabled_agents().items():
                remote_peers[name] = RemoteA2AAgent(name, cfg.url, httpx_client=self.remote_http_clients.get(name))
        self._extra_closables = list(remote_peers.values())
        for name, agent in agents.items():
            if isinstance(agent, BaseAgent):
                pool = remote_peers or agents
                agent.peers = {n: a for n, a in pool.items() if n != name}
        log.info("agents ready: %s", {n: type(a).__name__ for n, a in agents.items()})
        return agents
