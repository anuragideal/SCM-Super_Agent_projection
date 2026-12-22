from scm_agents.cli import _parse_set
from scm_agents.config import deep_merge, load_config


def test_defaults_load():
    cfg = load_config(environ={})
    assert cfg.llm.provider == "openai"
    assert set(cfg.enabled_agents()) == {"inventory", "safety_stock", "forecast", "sourcing"}
    assert cfg.agents["inventory"].rules[0].name == "negative_on_hand"


def test_env_override_and_expansion():
    env = {"SCM__LLM__MODEL": "gpt-oss:120b", "SCM__LLM__MAX_TOKENS": "2048", "GCP_PROJECT": "acme-prod",
           "SCM__AGENTS__FORECAST__ENABLED": "false"}
    cfg = load_config(environ=env)
    assert cfg.llm.model == "gpt-oss:120b"
    assert cfg.llm.max_tokens == 2048
    assert cfg.data_source.bigquery.project == "acme-prod"
    assert cfg.data_source.bigquery.dataset == "supply_chain"  # ${BQ_DATASET:-supply_chain}
    assert "forecast" not in cfg.enabled_agents()


def test_overrides_and_set_parser():
    cfg = load_config(overrides=_parse_set(["llm.enabled=false", "orchestrator.routing=keyword"]), environ={})
    assert cfg.llm.enabled is False and cfg.orchestrator.routing == "keyword"


def test_deep_merge_keeps_siblings():
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 3}}) == {"a": {"b": 3, "c": 2}}
