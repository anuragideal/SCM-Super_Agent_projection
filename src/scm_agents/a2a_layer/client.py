"""Remote agent proxy: looks exactly like a local agent, but every ``run`` is an A2A call."""

from __future__ import annotations

import logging

import httpx
from a2a.client import ClientConfig, create_client
from a2a.helpers import get_data_parts, new_data_part, new_message
from a2a.types import Role, SendMessageRequest

from scm_agents.core.models import AgentRequest, AgentResponse, SkillSpec

log = logging.getLogger(__name__)


class RemoteA2AAgent:
    """Implements ``AgentProtocol`` over A2A. ``httpx_client`` can be injected (tests use ASGI transport)."""

    def __init__(self, name: str, url: str, timeout: float = 600, httpx_client: httpx.AsyncClient | None = None):
        self.name = name
        self.url = url.rstrip("/")
        self.description = f"Remote agent at {self.url}"
        self._skills: list[SkillSpec] = []
        self._http = httpx_client or httpx.AsyncClient(timeout=timeout)
        self._client = None

    async def _get_client(self):
        if self._client is None:
            self._client = await create_client(
                self.url, client_config=ClientConfig(httpx_client=self._http, streaming=False)
            )
            card = getattr(self._client, "_card", None)  # resolved from /.well-known/agent-card.json
            if card is not None:
                self.description = card.description or self.description
                self._skills = [SkillSpec(id=s.id, name=s.name, description=s.description, tags=list(s.tags),
                                          examples=list(s.examples)) for s in card.skills]
        return self._client

    async def run(self, request: AgentRequest) -> AgentResponse:
        client = await self._get_client()
        msg = new_message(parts=[new_data_part(request.model_dump(mode="json"))], role=Role.ROLE_USER)
        async for event in client.send_message(SendMessageRequest(message=msg)):
            message = event.message if event.HasField("message") else None
            if message is None and event.HasField("task") and event.task.history:
                message = event.task.history[-1]
            if message is not None:
                data = get_data_parts(message.parts)
                if data:
                    return AgentResponse.model_validate(data[0])
        raise RuntimeError(f"A2A agent {self.name} at {self.url} returned no data")

    def skills_spec(self) -> list[SkillSpec]:
        return list(self._skills)

    async def aclose(self) -> None:
        await self._http.aclose()
