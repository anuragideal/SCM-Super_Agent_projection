"""LLM access: a provider-agnostic chat model factory and the anomaly reasoner.

The provider and model come from ``llm.*`` in the config and are created through LangChain's
``init_chat_model`` so OpenAI-compatible servers, Azure OpenAI, Vertex AI, Bedrock ... are a config change.
If the LLM is disabled or a call fails, agents fall back to the rule's own explanation so a run
never breaks because of the model.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from pydantic import BaseModel, Field

from scm_agents.config import LLMConfig
from scm_agents.core.models import Anomaly, Severity

log = logging.getLogger(__name__)


def build_chat_model(cfg: LLMConfig) -> Any:
    """Create a LangChain chat model from config."""
    from langchain.chat_models import init_chat_model

    kwargs: dict[str, Any] = {"max_tokens": cfg.max_tokens, "timeout": cfg.timeout_seconds,
                              **cfg.provider_extra.get(cfg.provider, {}), **cfg.extra}
    return init_chat_model(cfg.model, model_provider=cfg.provider, **kwargs)


# ----------------------------------------------------------------------------- schemas
class AnomalyInsight(BaseModel):
    anomaly_id: str = Field(description="The anomaly_id exactly as given in the input")
    root_cause: str = Field(description="Most likely root cause, one sentence")
    explanation: str = Field(description="Two to three sentences that tie the evidence (metrics) to the cause")
    recommended_action: str = Field(description="Concrete next step for a planner or store/DC team")
    confidence: float = Field(description="Confidence in the root cause, between 0 and 1")


class InsightBatch(BaseModel):
    insights: list[AnomalyInsight]
    summary: str = Field(description="Three to five sentence summary of the batch for a supply chain manager")


SYSTEM_PROMPT = """You are a senior supply chain analyst working inside the {agent} agent.
You receive anomalies detected by deterministic rules on {level} level data, each with the metrics
that triggered it, plus optional context from other agents.

For every anomaly, explain the most likely root cause using only the evidence provided, then give a
concrete, operational recommended action (who should do what). Typical causes include receiving or
shrink posting errors, carrier delays, allocation logic holding stock at the DC, stale safety stock
parameters, forecast bias, promotions or local events, and phantom inventory. When the evidence is thin,
say so and lower the confidence. Return one insight for every anomaly_id you are given.

Item cross-reference: when a record has item_grain, item_id is either a repl group (repl_group) or a WMT
item (wmt_item). One repl group holds several WMT items, often from different vendors (e.g. premium,
organic and regular bananas). Store stock, sales, forecast and out-of-stock are judged per repl group;
DC stock and DC -> store orders are per WMT item. A DC short on one WMT item while the group's other
WMT items have stock is a substitution / vendor issue, not necessarily a store out-of-stock.
At a DC, a WMT item's forecast demand is the group forecast x demand_share (its % of the group's
actual store sales; demand_share_basis says whether that % came from this DC's stores, the network or
an equal split).

Domain notes for this agent:
{domain_context}"""


class LLMReasoner:
    """Enriches anomalies with root cause, explanation and recommended action."""

    def __init__(self, cfg: LLMConfig, chat_model: Any | None = None):
        self.cfg = cfg
        self._model = chat_model
        self._structured = None
        self._disabled_reason: str | None = None if cfg.enabled else "llm.enabled is false"

    @property
    def available(self) -> bool:
        return self._disabled_reason is None

    def _structured_model(self):
        if self._structured is None:
            if self._model is None:
                self._model = build_chat_model(self.cfg)
            self._structured = self._model.with_structured_output(
                InsightBatch, method=self.cfg.structured_output_method
            )
        return self._structured

    async def reason(
        self,
        agent: str,
        level: str,
        anomalies: list[Anomaly],
        domain_context: str = "",
        extra_context: dict[str, Any] | None = None,
    ) -> tuple[list[Anomaly], str, list[str]]:
        """Return (anomalies, summary, errors). Anomalies are enriched in place when the LLM answers."""
        errors: list[str] = []
        if not anomalies:
            return anomalies, "No anomalies detected.", errors
        if not self.available:
            return anomalies, self.fallback_summary(agent, anomalies), errors

        ranked = sorted(anomalies, key=lambda a: a.severity.rank, reverse=True)[: self.cfg.max_anomalies_to_reason]
        by_id = {a.anomaly_id: a for a in ranked}
        summaries: list[str] = []
        size = max(1, self.cfg.max_anomalies_per_call)
        for start in range(0, len(ranked), size):
            batch = ranked[start : start + size]
            try:
                result: InsightBatch = await self._structured_model().ainvoke(
                    self._messages(agent, level, batch, domain_context, extra_context)
                )
            except Exception as exc:  # network, auth, refusal, schema ... never break the agent
                log.warning("LLM reasoning failed for %s: %s", agent, exc)
                errors.append(f"llm: {type(exc).__name__}: {exc}")
                break
            for ins in result.insights:
                a = by_id.get(ins.anomaly_id)
                if a is None:
                    continue
                a.root_cause = ins.root_cause
                a.explanation = ins.explanation
                a.recommended_action = ins.recommended_action
                a.confidence = min(1.0, max(0.0, ins.confidence))
                a.reasoned_by = f"llm:{self.cfg.model}"
            summaries.append(result.summary)
        summary = " ".join(summaries) if summaries else self.fallback_summary(agent, anomalies)
        return anomalies, summary, errors

    def _messages(self, agent, level, batch, domain_context, extra_context):
        payload = [
            {
                "anomaly_id": a.anomaly_id,
                "rule": a.rule,
                "severity": a.severity.value,
                "item_id": a.item_id,
                "location_id": a.location_id,
                "location_type": a.location_type,
                "finding": a.message,
                "metrics": a.metrics,
            }
            for a in batch
        ]
        user = "Anomalies:\n" + json.dumps(payload, indent=1, default=str)
        if extra_context:
            user += "\n\nContext from other agents and data tools:\n" + json.dumps(extra_context, indent=1, default=str)
        return [
            ("system", SYSTEM_PROMPT.format(agent=agent, level=level, domain_context=domain_context or "-")),
            ("user", user),
        ]

    @staticmethod
    def fallback_summary(agent: str, anomalies: list[Anomaly]) -> str:
        by_rule: dict[str, int] = {}
        for a in anomalies:
            by_rule[a.rule] = by_rule.get(a.rule, 0) + 1
        crit = sum(1 for a in anomalies if a.severity in (Severity.CRITICAL, Severity.HIGH))
        parts = ", ".join(f"{n} {r.replace('_', ' ')}" for r, n in sorted(by_rule.items(), key=lambda x: -x[1]))
        return f"{agent} found {len(anomalies)} anomalies ({crit} high or critical): {parts}."
