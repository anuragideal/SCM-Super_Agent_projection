"""Wrap any :class:`~scm_agents.core.base_agent.AgentProtocol` as an A2A JSON-RPC server.

Wire format: the caller sends a message with one data part holding an ``AgentRequest`` (or just a
text part with a question); the agent replies with a data part holding the ``AgentResponse``.
"""

from __future__ import annotations

import logging

from a2a.helpers import get_data_parts, new_data_message
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentProvider, AgentSkill
from starlette.applications import Starlette

from scm_agents import __version__
from scm_agents.core.base_agent import AgentProtocol
from scm_agents.core.models import AgentRequest

log = logging.getLogger(__name__)
PROTOCOL_VERSION = "1.0"
JSON = "application/json"


def build_agent_card(agent: AgentProtocol, url: str) -> AgentCard:
    return AgentCard(
        name=agent.name,
        description=agent.description,
        version=__version__,
        provider=AgentProvider(organization="SCM Super Agent", url=url),
        supported_interfaces=[AgentInterface(url=url, protocol_binding="JSONRPC", protocol_version=PROTOCOL_VERSION)],
        capabilities=AgentCapabilities(streaming=False),
        default_input_modes=[JSON, "text/plain"],
        default_output_modes=[JSON],
        skills=[
            AgentSkill(id=s.id, name=s.name, description=s.description, tags=s.tags, examples=s.examples)
            for s in agent.skills_spec()
        ],
    )


class AgentA2AExecutor(AgentExecutor):
    def __init__(self, agent: AgentProtocol):
        self.agent = agent

    async def execute(self, context: RequestContext, event_queue) -> None:
        data = get_data_parts(context.message.parts) if context.message else []
        if data and isinstance(data[0], dict):
            request = AgentRequest.model_validate(data[0])
        else:
            request = AgentRequest(question=context.get_user_input() or None)
        log.info("A2A %s <- %s", self.agent.name, request.model_dump(exclude_none=True))
        response = await self.agent.run(request)
        await event_queue.enqueue_event(
            new_data_message(response.model_dump(mode="json"), context_id=context.context_id, task_id=context.task_id)
        )

    async def cancel(self, context: RequestContext, event_queue) -> None:  # stateless, nothing to cancel
        return None


def build_a2a_app(agent: AgentProtocol, url: str) -> Starlette:
    card = build_agent_card(agent, url)
    handler = DefaultRequestHandler(agent_executor=AgentA2AExecutor(agent), task_store=InMemoryTaskStore(),
                                    agent_card=card)
    return Starlette(routes=create_agent_card_routes(card) + create_jsonrpc_routes(handler, rpc_url="/"))
