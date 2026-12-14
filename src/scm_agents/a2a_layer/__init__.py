"""A2A (agent-to-agent) protocol: expose any agent as an A2A server and call remote agents."""

from scm_agents.a2a_layer.client import RemoteA2AAgent
from scm_agents.a2a_layer.server import AgentA2AExecutor, build_a2a_app, build_agent_card

__all__ = ["AgentA2AExecutor", "RemoteA2AAgent", "build_a2a_app", "build_agent_card"]
