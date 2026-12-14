"""BaseAgent: the template every specialist agent follows.

Each agent is a small LangGraph state machine::

    fetch ──> detect ──> consult_peers ──> reason ──> report
     (MCP tools)  (rules)   (other agents    (LLM)
                             over A2A)

Subclasses only declare *what* they are (name, skills, domain notes, which tool to call) and
optionally override hooks. Everything else (rules, LLM, peers, transport) is injected, which is
what makes agents plug-and-play.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Any, ClassVar, Protocol, TypedDict, runtime_checkable

import pandas as pd
from langgraph.graph import END, START, StateGraph

from scm_agents.config import AgentConfig
from scm_agents.core.llm import LLMReasoner
from scm_agents.core.models import AgentRequest, AgentResponse, Anomaly, Level, SkillSpec
from scm_agents.core.rules import AnomalyRule, build_rules

log = logging.getLogger(__name__)


@runtime_checkable
class AgentProtocol(Protocol):
    """What the orchestrator and peers rely on. Local agents and remote A2A proxies both satisfy it."""

    name: str
    description: str

    async def run(self, request: AgentRequest) -> AgentResponse: ...

    def skills_spec(self) -> list[SkillSpec]: ...


class AgentState(TypedDict, total=False):
    request: AgentRequest
    level: Level
    records: list[dict[str, Any]]
    context: dict[str, Any]
    anomalies: list[Anomaly]
    peer_findings: dict[str, Any]
    summary: str
    errors: list[str]
    timings: dict[str, float]


class BaseAgent(ABC):
    #: unique type name (also the default config key)
    agent_type: ClassVar[str] = "base"
    description: ClassVar[str] = ""
    skills: ClassVar[list[SkillSpec]] = []
    #: extra instructions for the LLM about this domain
    domain_context: ClassVar[str] = ""
    #: rules for which peers are consulted, e.g. {"stockout": ["safety_stock", "forecast"]}
    peer_triggers: ClassVar[dict[str, list[str]]] = {}
    #: drop an anomaly when another rule already fired on the same item-location,
    #: e.g. {"stockout": ["negative_on_hand"]}
    suppressed_by: ClassVar[dict[str, list[str]]] = {}

    def __init__(
        self,
        config: AgentConfig,
        tools: "ToolGatewayLike",
        reasoner: LLMReasoner,
        name: str | None = None,
        peers: dict[str, AgentProtocol] | None = None,
        rules: list[AnomalyRule] | None = None,
    ):
        self.name = name or self.agent_type
        self.config = config
        self.params = config.params
        self.tools = tools
        self.reasoner = reasoner
        self.peers: dict[str, AgentProtocol] = peers or {}
        self.rules = rules if rules is not None else build_rules(config.rules)
        self.graph = self.build_graph()

    # ------------------------------------------------------------------ hooks
    @abstractmethod
    async def fetch(self, request: AgentRequest, level: Level) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Pull records (via MCP tools) at ``level``. Return (view, extra context for the LLM)."""

    def post_detect(self, anomalies: list[Anomaly], df: pd.DataFrame, request: AgentRequest) -> list[Anomaly]:
        """Optional: dedupe / re-rank / enrich anomalies after rules ran."""
        return anomalies

    def peer_request_for(self, peer: str, anomalies: list[Anomaly], level: Level) -> AgentRequest:
        items = sorted({a.item_id for a in anomalies if a.item_id})
        locs = sorted({a.location_id for a in anomalies if a.location_id})
        return AgentRequest(
            question=f"Context for {self.name} anomalies",
            level=level,
            item_ids=items or None,
            location_ids=locs or None,
            reason_with_llm=False,
            params={"consult_peers": False},
        )

    # ------------------------------------------------------------------ graph
    def build_graph(self):
        g = StateGraph(AgentState)
        g.add_node("fetch", self._node_fetch)
        g.add_node("detect", self._node_detect)
        g.add_node("consult_peers", self._node_consult_peers)
        g.add_node("reason", self._node_reason)
        g.add_node("report", self._node_report)
        g.add_edge(START, "fetch")
        g.add_edge("fetch", "detect")
        g.add_conditional_edges("detect", self._after_detect, ["consult_peers", "reason", "report"])
        g.add_edge("consult_peers", "reason")
        g.add_edge("reason", "report")
        g.add_edge("report", END)
        return g.compile()

    def _level(self, request: AgentRequest) -> Level:
        return Level(request.level or self.params.get("default_level", Level.ITEM_STORE))

    async def _node_fetch(self, state: AgentState) -> AgentState:
        t = time.perf_counter()
        request = state["request"]
        level = self._level(request)
        df, ctx = await self.fetch(request, level)
        return {
            "level": level,
            "records": df.to_dict("records"),
            "context": ctx,
            "timings": {"fetch": time.perf_counter() - t},
        }

    async def _node_detect(self, state: AgentState) -> AgentState:
        t = time.perf_counter()
        df = pd.DataFrame(state["records"])
        anomalies: list[Anomaly] = []
        errors = list(state.get("errors", []))
        for rule in self.rules:
            try:
                anomalies.extend(rule.evaluate(df, state["level"], self.name))
            except Exception as exc:
                log.exception("rule %s failed", rule.name)
                errors.append(f"rule {rule.name}: {exc}")
        anomalies = self._suppress(anomalies)
        anomalies = self.post_detect(anomalies, df, state["request"])
        anomalies.sort(key=lambda a: a.severity.rank, reverse=True)
        return {"anomalies": anomalies, "errors": errors,
                "timings": {**state.get("timings", {}), "detect": time.perf_counter() - t}}

    def _suppress(self, anomalies: list[Anomaly]) -> list[Anomaly]:
        if not self.suppressed_by:
            return anomalies
        fired = {(a.rule, a.item_id, a.location_id) for a in anomalies}
        return [
            a for a in anomalies
            if not any((r, a.item_id, a.location_id) in fired for r in self.suppressed_by.get(a.rule, []))
        ]

    def _peers_needed(self, state: AgentState) -> dict[str, list[Anomaly]]:
        if not state["request"].params.get("consult_peers", True) or not self.peers:
            return {}
        needed: dict[str, list[Anomaly]] = {}
        for a in state.get("anomalies", []):
            for peer in self.peer_triggers.get(a.rule, []):
                if peer in self.peers:
                    needed.setdefault(peer, []).append(a)
        return needed

    def _after_detect(self, state: AgentState) -> str:
        if not state.get("anomalies"):
            return "report"
        if self._peers_needed(state):
            return "consult_peers"
        return "reason"

    async def _node_consult_peers(self, state: AgentState) -> AgentState:
        """Agent-to-agent: ask peers (local or over A2A) about the same item-locations."""
        t = time.perf_counter()
        findings: dict[str, Any] = {}
        errors = list(state.get("errors", []))
        max_ids = int(self.params.get("max_peer_item_locations", 30))
        for peer_name, anomalies in self._peers_needed(state).items():
            req = self.peer_request_for(peer_name, anomalies[:max_ids], state["level"])
            try:
                resp = await self.peers[peer_name].run(req)
            except Exception as exc:
                log.warning("peer %s failed: %s", peer_name, exc)
                errors.append(f"peer {peer_name}: {exc}")
                continue
            items = set(req.item_ids or [])
            locs = set(req.location_ids or [])
            findings[peer_name] = [
                {"item_id": a.item_id, "location_id": a.location_id, "rule": a.rule, "finding": a.message}
                for a in resp.anomalies
                if (not items or a.item_id in items) and (not locs or a.location_id in locs)
            ][:50]
        return {"peer_findings": findings, "errors": errors,
                "timings": {**state.get("timings", {}), "consult_peers": time.perf_counter() - t}}

    async def _node_reason(self, state: AgentState) -> AgentState:
        t = time.perf_counter()
        anomalies = state["anomalies"]
        errors = list(state.get("errors", []))
        ctx = dict(state.get("context", {}))
        if state.get("peer_findings"):
            ctx["peer_agent_findings"] = state["peer_findings"]
        if state["request"].reason_with_llm:
            anomalies, summary, errs = await self.reasoner.reason(
                self.name, state["level"].value, anomalies, self.domain_context, ctx
            )
            errors.extend(errs)
        else:
            summary = LLMReasoner.fallback_summary(self.name, anomalies)
        return {"anomalies": anomalies, "summary": summary, "errors": errors,
                "timings": {**state.get("timings", {}), "reason": time.perf_counter() - t}}

    async def _node_report(self, state: AgentState) -> AgentState:
        if not state.get("anomalies"):
            return {"summary": f"{self.name}: no anomalies found for this scope."}
        return {}

    # ------------------------------------------------------------------ public
    async def run(self, request: AgentRequest) -> AgentResponse:
        state: AgentState = await self.graph.ainvoke({"request": request, "errors": []})
        resp = AgentResponse(
            agent=self.name,
            request_id=request.request_id,
            level=state["level"],
            records_analyzed=len(state.get("records", [])),
            anomalies=state.get("anomalies", []),
            summary=state.get("summary", ""),
            errors=state.get("errors", []),
            stats={"timings_sec": {k: round(v, 3) for k, v in state.get("timings", {}).items()},
                   "peers_consulted": sorted(state.get("peer_findings", {}) or [])},
        )
        resp.stats["by_severity"] = resp.counts_by_severity()
        resp.stats["by_rule"] = resp.counts_by_rule()
        return resp

    def skills_spec(self) -> list[SkillSpec]:
        return list(self.skills)

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.agent_type,
            "description": self.description,
            "rules": [repr(r) for r in self.rules],
            "peers": sorted(self.peers),
            "skills": [s.model_dump() for s in self.skills],
        }

    # ------------------------------------------------------------------ helpers for subclasses
    async def call_tool_df(self, tool: str, **arguments: Any) -> tuple[pd.DataFrame, dict[str, Any]]:
        payload = await self.tools.call(tool, arguments)
        records = payload.get("records", []) if isinstance(payload, dict) else payload
        meta = {k: v for k, v in (payload or {}).items() if k != "records"} if isinstance(payload, dict) else {}
        return pd.DataFrame(records), meta


class ToolGatewayLike(Protocol):
    async def call(self, tool: str, arguments: dict[str, Any] | None = None) -> Any: ...
