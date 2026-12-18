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
_LEVEL_TYPE = {"item_store": "store", "item_dc": "dc"}


class AgentTask(BaseModel):
    agent: str = Field(description="Name of the agent to call (one of the available agents)")
    level: Level = Field(description="item, item_store or item_dc")
    item_ids: list[str] | None = Field(default=None, description="Item ids mentioned or implied, else null")
    location_ids: list[str] | None = Field(default=None, description="Store/DC ids mentioned or implied, else null")
    department_ids: list[str] | None = Field(default=None, description="Item department numbers mentioned, else null")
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
is explained by low safety stock or forecast under-bias). Cite item and location ids. Do not invent data.
If the question asks for numbers (stock level, forecast, safety stock), answer with the current_position
figures first. If any requested id is in not_found, say so plainly at the top and don't guess."""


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

    @staticmethod
    def _find(patterns: list[str], text: str) -> list[str]:
        found: list[str] = []
        for pattern in patterns:
            for group in re.findall(pattern, text, flags=re.I):
                group = group if isinstance(group, str) else next((g for g in group if g), "")
                found += [d for d in re.findall(r"\d+", group) if d not in found]
        return found

    def extract_ids(self, text: str) -> dict[str, list[str]]:
        """Item, store and DC ids named in a question, e.g. "item 953 at store 1" -> 953 / 1."""
        return {"items": self._find(self.ocfg.item_id_patterns, text),
                "stores": self._find(self.ocfg.store_id_patterns, text),
                "dcs": self._find(self.ocfg.dc_id_patterns, text),
                "departments": self._find(self.ocfg.department_patterns, text)}

    def _departments(self, request: AgentRequest) -> list[str] | None:
        return request.department_ids or self.extract_ids(request.question or "")["departments"] or None

    def _ids(self, text: str) -> tuple[list[str] | None, list[str] | None]:
        ids = self.extract_ids(text)
        return ids["items"] or None, (ids["stores"] + ids["dcs"]) or None

    def _default_level(self, text: str, location_ids: list[str] | None) -> Level:
        t = text.lower()
        ids = self.extract_ids(text)
        if ids["stores"] or re.search(r"\bstores?\b", t):
            return Level.ITEM_STORE
        if ids["dcs"]:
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
        return [AgentTask(agent=a, level=level, item_ids=items, location_ids=locs,
                          department_ids=self._departments(request), rationale="keyword route") for a in chosen]

    async def _plan(self, state: SuperState) -> SuperState:
        request = state["request"]
        errors: list[str] = []
        if request.params.get("agents"):  # caller forced agents
            items, locs = self._ids(request.question or "")
            level = request.level or self._default_level(request.question or "", request.location_ids or locs)
            plan = [AgentTask(agent=a, level=level, item_ids=request.item_ids or items,
                              location_ids=request.location_ids or locs, department_ids=self._departments(request))
                    for a in request.params["agents"]]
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
                items, locs = self._ids(request.question)
                for t in plan:  # ids found by the patterns are authoritative
                    t.item_ids = request.item_ids or items or t.item_ids
                    t.location_ids = request.location_ids or locs or t.location_ids
                    t.department_ids = self._departments(request) or t.department_ids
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
                               location_ids=task.location_ids, department_ids=task.department_ids,
                               reason_with_llm=base.reason_with_llm,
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
        return {"answer": self._template_answer(results, state["request"].question or ""), "errors": errors}

    def _digest(self, results: dict[str, AgentResponse]) -> dict[str, Any]:
        cap = self.ocfg.max_anomalies_in_answer
        return {
            name: {
                "level": r.level.value,
                "records_analyzed": r.records_analyzed,
                "summary": r.summary,
                "not_found": r.stats.get("not_found"),
                "current_position": r.stats.get("positions"),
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
    def not_found(results: dict[str, AgentResponse]) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for r in results.values():
            for kind, ids in (r.stats.get("not_found") or {}).items():
                out[kind] = out.get(kind, []) + [i for i in ids if i not in out.get(kind, [])]
        return out

    def not_found_sentence(self, missing: dict[str, list[str]], question: str = "") -> str:
        """'Item 953 and store 1 are not in the data.' Uses the question to tell stores from DCs."""
        named = self.extract_ids(question)
        parts = []
        for kind, ids in (("item", missing.get("items", [])),
                          ("store", [i for i in missing.get("locations", []) if i in named["stores"]]),
                          ("DC", [i for i in missing.get("locations", []) if i in named["dcs"]]),
                          ("location", [i for i in missing.get("locations", [])
                                        if i not in named["stores"] and i not in named["dcs"]]),
                          ("department", missing.get("departments", []))):
            if ids:
                parts.append(f"{kind}{'s' if len(ids) > 1 else ''} {', '.join(ids)}")
        if not parts:
            return ""
        verb = "is" if len(parts) == 1 and sum(len(v) for v in missing.values()) == 1 else "are"
        text = " and ".join(parts)
        return f"{text[0].upper()}{text[1:]} {verb} not in the data. Check the number; ids are matched exactly."

    def _template_answer(self, results: dict[str, AgentResponse], question: str = "") -> str:
        from scm_agents.core.base_agent import BaseAgent

        lines = []
        missing = SuperAgent.not_found(results)
        if missing:
            lines.append(self.not_found_sentence(missing, question))
            if all(r.records_analyzed == 0 for r in results.values()):
                return "\n".join(lines + ["There is nothing to analyse for this question."])
        for name, r in results.items():
            lines.append(f"[{name}] {r.stats.get('base_summary', r.summary)}")
            if r.stats.get("position_text"):
                lines.append(r.stats["position_text"])
            for a in r.anomalies[:5]:
                where = BaseAgent.where({"item_id": a.item_id, "location_id": a.location_id,
                                         "location_type": a.location_type or _LEVEL_TYPE.get(a.level.value)})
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
            stats={"routing": state.get("routing"), "plan": [t.model_dump(mode="json") for t in state.get("plan", [])],
                   "not_found": self.not_found(state.get("results", {})),
                   "positions": {n: {"rows": r.stats["positions"], "columns": r.stats.get("position_columns", [])}
                                 for n, r in state.get("results", {}).items() if r.stats.get("positions")}},
        )

    def skills_spec(self) -> list[SkillSpec]:
        return [SkillSpec(id="supply_chain_qa", name="Supply chain Q&A",
                          description="Answer inventory, safety stock and forecast questions across agents.",
                          tags=["supply chain", "orchestrator"],
                          examples=["Why are stores served by DC 902 running out of item 1007?"])]
