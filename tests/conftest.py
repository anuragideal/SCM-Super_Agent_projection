from __future__ import annotations

import json
import re
from datetime import date
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from scm_agents.config import load_config
from scm_agents.core.llm import AnomalyInsight, InsightBatch
from scm_agents.data.synthetic import SyntheticDataSource

AS_OF = date(2026, 12, 14)


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("synthetic")


@pytest.fixture(scope="session")
def config(data_dir):
    return load_config(
        overrides={
            "llm": {"enabled": False, "extra": {}},
            "data_source": {"synthetic": {"path": str(data_dir), "as_of_date": AS_OF.isoformat(), "regenerate": True,
                                           "n_dcs": 3}},  # tests were written against 3 DCs
        },
        environ={},
    )


@pytest.fixture(scope="session")
def source(config):
    return SyntheticDataSource(config.data_source.synthetic)


@pytest.fixture(scope="session")
def planted(config, source):
    """What the generator injected (kept in memory; the generator is deterministic for a fixed seed)."""
    from scm_agents.data.synthetic import SyntheticDataGenerator

    gen = SyntheticDataGenerator(config.data_source.synthetic)
    gen.generate()
    return gen.planted_anomalies()


class StubStructured:
    def __init__(self, schema, parent: "StubChat"):
        self.schema, self.parent = schema, parent

    async def ainvoke(self, messages):
        self.parent.calls.append((self.schema.__name__, messages))
        if self.parent.fail:
            raise RuntimeError("stub LLM failure")
        if self.schema is InsightBatch:
            user = messages[-1][1]
            payload = json.loads(user.split("Anomalies:\n", 1)[1].split("\n\nContext from", 1)[0])
            return InsightBatch(
                insights=[
                    AnomalyInsight(anomaly_id=a["anomaly_id"], root_cause=f"stub cause for {a['rule']}",
                                   explanation="stub explanation", recommended_action="stub action", confidence=0.8)
                    for a in payload
                ],
                summary="stub summary",
            )
        return self.parent.plan


class StubChat:
    """Minimal stand-in for a LangChain chat model (structured output + plain ainvoke)."""

    def __init__(self, plan: Any = None, fail: bool = False):
        self.plan, self.fail, self.calls = plan, fail, []

    def with_structured_output(self, schema, method=None):
        return StubStructured(schema, self)

    async def ainvoke(self, messages):
        self.calls.append(("text", messages))
        if self.fail:
            raise RuntimeError("stub LLM failure")
        ids = sorted(set(re.findall(r"\b10\d\d\b", json.dumps(messages, default=str))))[:3]
        return AIMessage(content="stub answer mentioning " + ", ".join(ids))


@pytest.fixture
def stub_chat():
    return StubChat()
