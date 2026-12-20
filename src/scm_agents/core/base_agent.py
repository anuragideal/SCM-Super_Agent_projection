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

#: Optional item-file columns shown at the front of the current-position table when present.
ITEM_POSITION_ATTRS: dict[str, tuple[str, str]] = {"department": ("department", "text"),
                                                   "chamber": ("chamber", "text"),
                                                   "repl_group_id": ("repl group", "text"),
                                                   "vendor_id": ("vendor", "text")}
#: attributes a repl group takes from its WMT items when they all agree (vendor differs per WMT item)
GROUP_SHARED_ATTRS = ("department", "chamber")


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
    #: columns shown as the current position when a question names specific items / locations:
    #: column -> (label, kind) with kind "num", "pct" or "text"
    position_columns: ClassVar[dict[str, tuple[str, str]]] = {}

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
            params={"consult_peers": False, "check_ids": False},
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

    async def unknown_ids(self, request: AgentRequest, item_attrs: dict[str, dict[str, Any]] | None = None,
                          ) -> dict[str, list[str]]:
        """Requested item / location ids that are not in the master data at all.

        When ``item_attrs`` is given it is filled with the optional item attributes (e.g. chamber)
        of the requested items, so the current-position table can show them."""
        out: dict[str, list[str]] = {}
        if request.item_ids:
            df, _ = await self.call_tool_df("get_items", item_ids=list(request.item_ids))
            known = set(df["item_id"].astype(str)) if "item_id" in df else set()
            if "repl_group_id" in df:  # a repl group number is a known id too
                known |= set(df["repl_group_id"].dropna().astype(str))
            out["items"] = [i for i in request.item_ids if str(i) not in known]
            if item_attrs is not None and "item_id" in df:
                cols = [c for c in ITEM_POSITION_ATTRS if c in df]
                for r in df[["item_id", *cols]].to_dict("records"):
                    item_attrs[str(r["item_id"])] = {c: r[c] for c in cols if r[c] is not None and not pd.isna(r[c])}
                if "repl_group_id" in df:
                    for grp, members in df.dropna(subset=["repl_group_id"]).groupby("repl_group_id"):
                        shared = {c: members[c].iloc[0] for c in GROUP_SHARED_ATTRS
                                  if c in members and members[c].nunique(dropna=False) == 1
                                  and not pd.isna(members[c].iloc[0])}
                        item_attrs.setdefault(str(grp), {**shared, "repl_group_id": str(grp)})
        if request.location_ids:
            df, _ = await self.call_tool_df("get_locations")
            known = set(df["location_id"].astype(str)) if "location_id" in df else set()
            out["locations"] = [i for i in request.location_ids if str(i) not in known]
        return {k: v for k, v in out.items() if v}

    async def resolve_departments(self, request: AgentRequest) -> tuple[AgentRequest, list[str]]:
        """Turn the request's department numbers into their item ids (kept within any items also named).

        Returns the updated request and the department numbers that have no items."""
        df, _ = await self.call_tool_df("get_items", departments=list(request.department_ids or []))
        if "department" not in df:
            return request.model_copy(update={"item_ids": []}), list(request.department_ids or [])
        found = set(df["department"].astype(str))
        missing = [d for d in request.department_ids or [] if str(d) not in found]
        items = [str(i) for i in df["item_id"]]
        if request.item_ids:
            items = [i for i in request.item_ids if i in set(items)]
        return request.model_copy(update={"item_ids": items}), missing

    async def _node_fetch(self, state: AgentState) -> AgentState:
        t = time.perf_counter()
        request = state["request"]
        level = self._level(request)
        errors = list(state.get("errors", []))
        not_found: dict[str, list[str]] = {}
        item_attrs: dict[str, dict[str, Any]] = {}
        if request.department_ids:  # "department 12": analyse that department's items
            try:
                request, missing = await self.resolve_departments(request)
                if missing:
                    not_found["departments"] = missing
            except Exception as exc:
                errors.append(f"department lookup: {type(exc).__name__}: {exc}")
                request = request.model_copy(update={"item_ids": []})
        if request.params.get("check_ids", True) and (request.item_ids or request.location_ids):
            try:
                not_found = {**await self.unknown_ids(request, item_attrs), **not_found}
            except Exception as exc:  # the check is a courtesy; never block the analysis on it
                errors.append(f"id check: {type(exc).__name__}: {exc}")
        no_dept_items = request.department_ids is not None and len(request.department_ids) > 0 \
            and not request.item_ids
        nothing_left = no_dept_items or (request.item_ids and len(not_found.get("items", [])) == len(request.item_ids)) or \
            (request.location_ids and len(not_found.get("locations", [])) == len(request.location_ids))
        if nothing_left:  # every requested item (or location) is unknown: nothing to analyse
            df, ctx = pd.DataFrame(), {}
        else:
            df, ctx = await self.fetch(request, level)
        return {
            "request": request,
            "level": level,
            "records": df.to_dict("records"),
            "context": {**ctx, "not_found": not_found, "item_attrs": item_attrs},
            "errors": errors,
            "timings": {"fetch": time.perf_counter() - t},
        }

    async def _node_detect(self, state: AgentState) -> AgentState:
        t = time.perf_counter()
        df = pd.DataFrame(state["records"])
        anomalies: list[Anomaly] = []
        errors = list(state.get("errors", []))
        if df.empty:
            return {"anomalies": [], "errors": errors}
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
            if not state.get("records"):
                return {"summary": f"{self.name}: no records match this question."}
            return {"summary": f"{self.name}: no anomalies found for this scope."}
        return {}

    # ------------------------------------------------------------------ position + not-found text
    @staticmethod
    def _fmt(value: Any, kind: str) -> str:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return "none" if kind == "text" else "-"
        if kind == "pct":
            return f"{float(value) * 100:.0f}%"
        if kind == "num" and isinstance(value, (int, float)):
            return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.1f}"
        return str(value)

    @staticmethod
    def where(row: dict[str, Any]) -> str:
        loc, kind = row.get("location_id"), row.get("location_type")
        what = {"repl_group": "repl group", "wmt_item": "WMT item"}.get(str(row.get("item_grain")), "item")
        if not loc or loc == "ALL":
            return f"{what} {row.get('item_id')} (all locations)"
        label = {"store": "store", "dc": "DC"}.get(str(kind), "location")
        return f"{what} {row.get('item_id')} at {label} {loc}"

    def positions(self, request: AgentRequest, records: list[dict[str, Any]],
                  item_attrs: dict[str, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        """Current numbers for the item-locations a question names (empty for broad questions)."""
        limit = int(self.params.get("position_row_limit", 25))
        if not self.position_columns or not (request.item_ids or request.location_ids) or not records \
                or len(records) > limit or not request.params.get("check_ids", True):
            return []
        keep = ["item_id", "location_id", "location_type", "item_grain", *self.position_columns]
        default_type = {Level.ITEM_STORE: "store", Level.ITEM_DC: "dc"}.get(self._level(request))
        attrs = item_attrs or {}
        rows = []
        for r in records:
            row = {**attrs.get(str(r.get("item_id")), {}), **{k: r.get(k) for k in keep if k in r},
                   "location_type": r.get("location_type") or default_type}
            if r.get("repl_group_id") and not pd.isna(r.get("repl_group_id")):
                row["repl_group_id"] = r["repl_group_id"]
            rows.append(row)
        return rows

    def columns_for(self, rows: list[dict[str, Any]]) -> dict[str, tuple[str, str]]:
        """Position columns, led by item attributes such as chamber when the item file has them."""
        extra = {c: v for c, v in ITEM_POSITION_ATTRS.items() if any(c in r for r in rows)}
        return {**extra, **self.position_columns}

    def position_text(self, rows: list[dict[str, Any]]) -> str:
        lines = []
        columns = self.columns_for(rows)
        for r in rows:
            parts = [f"{label} {self._fmt(r.get(col), kind)}" for col, (label, kind) in columns.items()
                     if col in r]
            lines.append(f"  - {self.where(r)}: " + ", ".join(parts))
        return "\n".join(lines)

    @staticmethod
    def not_found_text(not_found: dict[str, list[str]]) -> str:
        parts = []
        if not_found.get("items"):
            ids = not_found["items"]
            parts.append(("item " if len(ids) == 1 else "items ") + ", ".join(map(str, ids)))
        if not_found.get("locations"):
            ids = not_found["locations"]
            parts.append(("location " if len(ids) == 1 else "locations ") + ", ".join(map(str, ids)))
        if not_found.get("departments"):
            ids = not_found["departments"]
            parts.append(("department " if len(ids) == 1 else "departments ") + ", ".join(map(str, ids)))
        return f"Not found in the data: {' and '.join(parts)}." if parts else ""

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
        not_found = (state.get("context") or {}).get("not_found") or {}
        positions = self.positions(state.get("request", request), state.get("records", []),
                                   (state.get("context") or {}).get("item_attrs"))
        head = []
        if not_found:
            resp.stats["not_found"] = not_found
            head.append(self.not_found_text(not_found))
        if positions:
            resp.stats["positions"] = positions
            resp.stats["position_columns"] = [[c, label] for c, (label, _) in self.columns_for(positions).items()]
            head.append(f"Current position ({self.name}):\n" + self.position_text(positions))
        if head:
            resp.stats["base_summary"] = resp.summary
            resp.stats["position_text"] = self.position_text(positions) if positions else ""
            resp.summary = "\n".join([*head, resp.summary])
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
        return _restore_numeric(pd.DataFrame(records)), meta


def _restore_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """JSON turns a missing number into null, which leaves a column of numbers and None as 'object'.
    Make those columns numeric again (None -> NaN). Text columns, ids included, are left alone."""
    for col in df.columns:
        if df[col].dtype == object:
            values = df[col].dropna()
            if len(values) and not values.map(lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)).all():
                continue
            if len(values) == 0 and col.endswith(("_id", "_type", "_date")):
                continue
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


class ToolGatewayLike(Protocol):
    async def call(self, tool: str, arguments: dict[str, Any] | None = None) -> Any: ...
