"""Domain objects exchanged between agents, tools and the orchestrator."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Level(str, Enum):
    """Granularity at which an agent pulls and analyses records."""

    ITEM = "item"              # one row per item, all locations summed
    ITEM_STORE = "item_store"  # one row per item x store
    ITEM_DC = "item_dc"        # one row per item x distribution center


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return ["low", "medium", "high", "critical"].index(self.value)


class AgentRequest(BaseModel):
    """What a caller (user, CLI, super agent, another agent over A2A) asks an agent to do."""

    request_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    question: str | None = None
    level: Level | None = None
    item_ids: list[str] | None = None
    location_ids: list[str] | None = None
    department_ids: list[str] | None = None   # item departments; resolved to their items before fetching
    params: dict[str, Any] = Field(default_factory=dict)
    reason_with_llm: bool = True


class Anomaly(BaseModel):
    anomaly_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:10])
    agent: str
    rule: str
    severity: Severity
    level: Level
    item_id: str | None = None
    location_id: str | None = None
    location_type: str | None = None
    message: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    # Filled by the reasoning step (LLM or rule fallback)
    root_cause: str | None = None
    explanation: str | None = None
    recommended_action: str | None = None
    confidence: float | None = None
    reasoned_by: str | None = None

    @property
    def key(self) -> str:
        return f"{self.rule}|{self.item_id}|{self.location_id}"


class AgentResponse(BaseModel):
    agent: str
    request_id: str
    level: Level
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    records_analyzed: int = 0
    anomalies: list[Anomaly] = Field(default_factory=list)
    summary: str = ""
    stats: dict[str, Any] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)

    def counts_by_severity(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for a in self.anomalies:
            out[a.severity.value] = out.get(a.severity.value, 0) + 1
        return out

    def counts_by_rule(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for a in self.anomalies:
            out[a.rule] = out.get(a.rule, 0) + 1
        return out


class SkillSpec(BaseModel):
    """Describes an agent capability; published in the A2A agent card."""

    id: str
    name: str
    description: str
    tags: list[str] = Field(default_factory=list)
    examples: list[str] = Field(default_factory=list)
