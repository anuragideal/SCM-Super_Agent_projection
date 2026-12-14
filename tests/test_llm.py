from scm_agents.config import LLMConfig
from scm_agents.core.llm import LLMReasoner
from scm_agents.core.models import AgentRequest, Anomaly, Level, Severity
from scm_agents.core.runtime import AgentRuntime

from .conftest import StubChat


def _anoms(n):
    return [Anomaly(agent="t", rule="stockout", severity=Severity.HIGH, level=Level.ITEM_STORE,
                    item_id=f"SKU-{i:04d}", location_id="ST-0101", message="m") for i in range(n)]


async def test_reasoner_enriches_in_batches():
    chat = StubChat()
    r = LLMReasoner(LLMConfig(max_anomalies_per_call=2, max_anomalies_to_reason=5), chat_model=chat)
    anomalies, summary, errors = await r.reason("t", "item_store", _anoms(7))
    assert errors == [] and "stub summary" in summary
    assert sum(a.reasoned_by == "llm:gpt-oss:20b" for a in anomalies) == 5
    assert len([c for c in chat.calls if c[0] == "InsightBatch"]) == 3


async def test_reasoner_failure_falls_back():
    r = LLMReasoner(LLMConfig(), chat_model=StubChat(fail=True))
    anomalies, summary, errors = await r.reason("t", "item_store", _anoms(2))
    assert errors and "found 2 anomalies" in summary


async def test_agent_with_llm_and_peer_context(config, source):
    cfg = config.model_copy(update={"llm": config.llm.model_copy(update={"enabled": True})})
    chat = StubChat()
    async with AgentRuntime(cfg, source=source, chat_model=chat) as rt:
        resp = await rt.agents["inventory"].run(AgentRequest(level=Level.ITEM_STORE))
    reasoned = [a for a in resp.anomalies if a.reasoned_by and a.reasoned_by.startswith("llm")]
    assert reasoned and reasoned[0].root_cause.startswith("stub cause")
    prompt = chat.calls[0][1][-1][1]
    assert "peer_agent_findings" in prompt  # A2A/peer context reached the LLM
