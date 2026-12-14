"""Super agent: plans which specialist agents to call, calls them (locally or over A2A) in
parallel, and writes one answer.

LangGraph flow::

    plan ──> dispatch ──> synthesize
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from scm_agents.config import AppConfig
from scm_agents.core.base_agent import AgentProtocol
from scm_agents.core.llm import build_chat_model
from scm_agents.core.models import AgentRequest, AgentResponse, Anomaly, Level, SkillSpec

log = logging.getLogger(__name__)


class AgentTask(BaseModel):
    agent: str = Field(description="Name of the agent to call (one of the available agents)")
    level: Level = Field(description="item, item_store or item_dc")
    item_ids: list[str] | None = Field(default=None, description="Item ids mentioned or implied, else null")
    location_ids: list[str] | None = Field(default=None, description="Store/DC ids mentioned or implied, else null")
    rationale: str = Field(default="", description="Why this agent is needed")


class RoutingPlan(BaseModel):
    tasks: list[AgentTask]


class SuperState(TypedDict, total=False):
    request: AgentRequest
    plan: list[AgentTask]
    routing: str
    results: dict[str, AgentResponse]
    answer: str
    errors: list[str]


PLAN_PROMPT = """You route supply chain questions to specialist agents.
Available agents:
{agents}

Pick the smallest set of agents that can answer the question, and for each choose the level:
item (network total), item_store, or item_dc. Use item_dc when the question is about DCs / warehouses,
item_store for stores, item for network-wide questions. Only copy ids that appear in the question."""

ANSWER_PROMPT = """You are a supply chain super agent. Specialist agents ran on the user's question and
returned the findings below (rule-detected anomalies with root cause and recommended action).
Write a concise answer for a supply chain manager: lead with the direct answer, then the most important
issues grouped by theme (who should do what), then cross-agent connections (for example a stockout that
is explained by low safety stock or forecast under-bias). Cite item and location ids. Do not invent data."""


class SuperAgent:
    """Orchestrator. Also satisfies ``AgentProtocol`` so it can itself be exposed over A2A."""

    name = "super_agent"
    description = "Supply chain super agent: routes questions to inventory, safety stock and forecast agents."

    def __init__(self, config: AppConfig, agents: dict[str, AgentProtocol], chat_model: Any | None = None):
        self.config = config
        self.ocfg = config.orchestrator
        self.agents = agents
        self._chat = chat_model
        self.graph = self._build_graph()

    # ----------------------------------------------------------------- LLM
    @property
    def llm_enabled(self) -> bool:
        return self.config.llm.enabled

    def chat(self):
        if self._chat is None:
            self._chat = build_chat_model(self.config.llm)
        return self._chat

    # ----------------------------------------------------------------- graph
    def _build_graph(self):
        g = StateGraph(SuperState)
        g.add_node("plan", self._plan)
        g.add_node("dispatch", self._dispatch)
        g.add_node("synthesize", self._synthesize)
        g.add_edge(START, "plan")
        g.add_edge("plan", "dispatch")
        g.add_edge("dispatch", "synthesize")
        g.add_edge("synthesize", END)
        return g.compile()

    def _ids(self, text: str) -> tuple[list[str] | None, list[str] | None]:
        items = sorted(set(re.findall(self.ocfg.item_id_pattern, text, flags=re.I)))
        locs = sorted(set(re.findall(self.ocfg.location_id_pattern, text, flags=re.I)))
        return [i.upper() for i in items] or None, [loc.upper() for loc in locs] or None

    def _default_level(self, text: str, location_ids: list[str] | None) -> Level:
        t = text.lower()
        if re.search(r"\bstores?\b", t):
            return Level.ITEM_STORE
        if location_ids and all(x.upper().startswith("DC") for x in location_ids):
            return Level.ITEM_DC
        if re.search(r"\b(dc|dcs|warehouse|distribution center)\b", t):
            return Level.ITEM_DC
        if re.search(r"\b(network|overall|total|company)\b", t) and not location_ids:
            return Level.ITEM
        return Level.ITEM_STORE

    def keyword_plan(self, request: AgentRequest) -> list[AgentTask]:
        text = request.question or ""
        items, locs = self._ids(text)
        items, locs = request.item_ids or items, request.location_ids or locs
        level = request.level or self._default_level(text, locs)
        lower = text.lower()
        chosen = [name for name, words in self.ocfg.keyword_routes.items()
                  if name in self.agents and any(w in lower for w in words)]
        if self.ocfg.routing == "all" or not chosen:
            chosen = list(self.agents)
        return [AgentTask(agent=a, level=level, item_ids=items, location_ids=locs, rationale="keyword route")
                for a in chosen]

    async def _plan(self, state: SuperState) -> SuperState:
        request = state["request"]
        errors: list[str] = []
        if request.params.get("agents"):  # caller forced agents
            items, locs = self._ids(request.question or "")
            level = request.level or self._default_level(request.question or "", request.location_ids or locs)
            plan = [AgentTask(agent=a, level=level, item_ids=request.item_ids or items,
                              location_ids=request.location_ids or locs) for a in request.params["agents"]]
            return {"plan": plan, "routing": "explicit", "errors": errors}
        if self.ocfg.routing == "llm" and self.llm_enabled and request.question:
            try:
                agents_txt = "\n".join(
                    f"- {n}: {a.description} Skills: " + "; ".join(s.description for s in a.skills_spec())
                    for n, a in self.agents.items()
                )
                planner = self.chat().with_structured_output(RoutingPlan, method=self.config.llm.structured_output_method)
                result: RoutingPlan = await planner.ainvoke(
                    [("system", PLAN_PROMPT.format(agents=agents_txt)), ("user", request.question)]
                )
                plan = [t for t in result.tasks if t.agent in self.agents]
                if plan:
                    if request.level:
                        for t in plan:
                            t.level = request.level
                    return {"plan": plan, "routing": "llm", "errors": errors}
            except Exception as exc:
                log.warning("LLM routing failed, using keywords: %s", exc)
                errors.append(f"routing llm: {type(exc).__name__}: {exc}")
        return {"plan": self.keyword_plan(request), "routing": "keyword", "errors": errors}

    async def _dispatch(self, state: SuperState) -> SuperState:
        base = state["request"]
        errors = list(state.get("errors", []))

        async def call(task: AgentTask) -> tuple[str, AgentResponse | None]:
            req = AgentRequest(question=base.question, level=task.level, item_ids=task.item_ids,
                               location_ids=task.location_ids, reason_with_llm=base.reason_with_llm,
                               params={k: v for k, v in base.params.items() if k != "agents"})
            try:
                return task.agent, await self.agents[task.agent].run(req)
            except Exception as exc:
                log.exception("agent %s failed", task.agent)
                errors.append(f"{task.agent}: {type(exc).__name__}: {exc}")
                return task.agent, None

        pairs = await asyncio.gather(*(call(t) for t in state["plan"]))
        return {"results": {name: r for name, r in pairs if r is not None}, "errors": errors}

    async def _synthesize(self, state: SuperState) -> SuperState:
        results = state.get("results", {})
        errors = list(state.get("errors", []))
        if not results:
            return {"answer": "No agent returned results. " + "; ".join(errors), "errors": errors}
        digest = self._digest(results)
        if self.llm_enabled and state["request"].reason_with_llm:
            try:
                msg = await self.chat().ainvoke([
                    ("system", ANSWER_PROMPT),
                    ("user", f"Question: {state['request'].question}\n\nAgent findings:\n"
                             + json.dumps(digest, indent=1, default=str)),
                ])
                text = msg.text if isinstance(getattr(msg, "text", None), str) else str(msg.content)
                return {"answer": text.strip(), "errors": errors}
            except Exception as exc:
                log.warning("LLM synthesis failed: %s", exc)
                errors.append(f"synthesis llm: {type(exc).__name__}: {exc}")
        return {"answer": self._template_answer(results), "errors": errors}

    def _digest(self, results: dict[str, AgentResponse]) -> dict[str, Any]:
        cap = self.ocfg.max_anomalies_in_answer
        return {
            name: {
                "level": r.level.value,
                "records_analyzed": r.records_analyzed,
                "summary": r.summary,
                "by_rule": r.counts_by_rule(),
                "top_anomalies": [
                    {k: v for k, v in a.model_dump(mode="json").items()
                     if k in ("rule", "severity", "item_id", "location_id", "message", "root_cause",
                              "recommended_action", "confidence")}
                    for a in r.anomalies[:cap]
                ],
            }
            for name, r in results.items()
        }

    @staticmethod
    def _template_answer(results: dict[str, AgentResponse]) -> str:
        lines = []
        for name, r in results.items():
            lines.append(f"[{name}] {r.summary}")
            for a in r.anomalies[:5]:
                where = f"{a.item_id} @ {a.location_id}" if a.location_id else str(a.item_id)
                lines.append(f"  - {a.severity.value.upper()} {a.rule}: {where} - {a.message} "
                             f"Action: {a.recommended_action}")
        return "\n".join(lines)

    # ----------------------------------------------------------------- public
    async def ask(self, question: str, **kwargs: Any) -> dict[str, Any]:
        state = await self.graph.ainvoke({"request": AgentRequest(question=question, **kwargs), "errors": []})
        return {
            "question": question,
            "routing": state.get("routing"),
            "plan": [t.model_dump(mode="json") for t in state.get("plan", [])],
            "answer": state.get("answer", ""),
            "results": {k: v.model_dump(mode="json") for k, v in state.get("results", {}).items()},
            "errors": state.get("errors", []),
        }

    async def run(self, request: AgentRequest) -> AgentResponse:
        state = await self.graph.ainvoke({"request": request, "errors": []})
        anomalies: list[Anomaly] = [a for r in state.get("results", {}).values() for a in r.anomalies]
        levels = [t.level for t in state.get("plan", [])]
        return AgentResponse(
            agent=self.name, request_id=request.request_id, level=levels[0] if levels else Level.ITEM_STORE,
            records_analyzed=sum(r.records_analyzed for r in state.get("results", {}).values()),
            anomalies=anomalies, summary=state.get("answer", ""), errors=state.get("errors", []),
            stats={"routing": state.get("routing"), "plan": [t.model_dump(mode="json") for t in state.get("plan", [])]},
        )

    def skills_spec(self) -> list[SkillSpec]:
        return [SkillSpec(id="supply_chain_qa", name="Supply chain Q&A",
                          description="Answer inventory, safety stock and forecast questions across agents.",
                          tags=["supply chain", "orchestrator"],
                          examples=["Why are stores served by DC-02 running out of SKU-0007?"])]
