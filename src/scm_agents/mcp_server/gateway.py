"""How agents call tools. Agents depend on :class:`ToolGateway`, never on MCP details.

``MCPToolGateway`` talks MCP over one of three transports (from ``mcp.transport``):

* ``inprocess`` - server and client share the process through memory streams (default, tests, demo)
* ``stdio``     - spawns ``mcp.stdio_command`` as a subprocess
* ``http``      - connects to a running server at ``mcp.http_url`` (streamable HTTP)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from abc import ABC, abstractmethod
from contextlib import AsyncExitStack
from typing import Any

from mcp import ClientSession

from scm_agents.config import AppConfig, MCPConfig

log = logging.getLogger(__name__)


class ToolError(RuntimeError):
    pass


class ToolGateway(ABC):
    @abstractmethod
    async def call(self, tool: str, arguments: dict[str, Any] | None = None) -> Any: ...

    @abstractmethod
    async def list_tools(self) -> list[str]: ...

    async def __aenter__(self) -> "ToolGateway":
        return self

    async def __aexit__(self, *exc) -> None:
        return None


class MCPToolGateway(ToolGateway):
    def __init__(self, cfg: MCPConfig, server_factory=None):
        """``server_factory`` returns a FastMCP server for the ``inprocess`` transport."""
        self.cfg = cfg
        self._server_factory = server_factory
        self._stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None
        self._lock = asyncio.Lock()

    @classmethod
    def from_config(cls, config: AppConfig, source=None) -> "MCPToolGateway":
        from scm_agents.mcp_server.server import build_mcp_server

        return cls(config.mcp, server_factory=lambda: build_mcp_server(config, source))

    async def __aenter__(self) -> "MCPToolGateway":
        self._stack = AsyncExitStack()
        transport = self.cfg.transport
        if transport == "inprocess":
            from mcp.shared.memory import create_connected_server_and_client_session

            if self._server_factory is None:
                raise ValueError("inprocess transport needs a server_factory")
            server = self._server_factory()
            self._session = await self._stack.enter_async_context(
                create_connected_server_and_client_session(server, raise_exceptions=True)
            )
        elif transport == "stdio":
            from mcp import StdioServerParameters
            from mcp.client.stdio import stdio_client

            cmd = self.cfg.stdio_command
            read, write = await self._stack.enter_async_context(
                stdio_client(StdioServerParameters(command=cmd[0], args=cmd[1:], env=dict(os.environ)))
            )
            self._session = await self._stack.enter_async_context(ClientSession(read, write))
            await self._session.initialize()
        elif transport == "http":
            from mcp.client.streamable_http import streamable_http_client

            read, write, _ = await self._stack.enter_async_context(streamable_http_client(self.cfg.http_url))
            self._session = await self._stack.enter_async_context(ClientSession(read, write))
            await self._session.initialize()
        else:
            raise ValueError(f"Unknown MCP transport {transport}")
        log.debug("MCP gateway connected via %s", transport)
        return self

    async def __aexit__(self, *exc) -> None:
        if self._stack is not None:
            await self._stack.aclose()
        self._stack = self._session = None

    def _require(self) -> ClientSession:
        if self._session is None:
            raise ToolError("Gateway is not connected; use 'async with gateway:'")
        return self._session

    async def list_tools(self) -> list[str]:
        result = await self._require().list_tools()
        return [t.name for t in result.tools]

    async def call(self, tool: str, arguments: dict[str, Any] | None = None) -> Any:
        args = {k: v for k, v in (arguments or {}).items() if v is not None}
        async with self._lock:
            result = await self._require().call_tool(tool, args)
        text = "".join(getattr(c, "text", "") for c in result.content)
        if result.isError:
            raise ToolError(f"{tool} failed: {text}")
        if result.structuredContent is not None:
            sc = result.structuredContent
            return sc.get("result", sc) if set(sc) == {"result"} else sc
        return json.loads(text) if text else None
