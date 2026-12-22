"""Typed, layered configuration.

Order of precedence (last wins):
    packaged ``config/default.yaml``  ->  user YAML file(s)  ->  ``SCM__*`` environment variables

Inside YAML, ``${VAR}`` and ``${VAR:-default}`` are expanded from the environment.
"""

from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from datetime import date
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

ENV_PREFIX = "SCM__"
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "default.yaml"


# --------------------------------------------------------------------------- models
class AppSettings(BaseModel):
    name: str = "scm-super-agent"
    log_level: str = "INFO"
    report_dir: str = "reports"


class LLMConfig(BaseModel):
    enabled: bool = True
    provider: str = "openai"   # any LangChain init_chat_model provider; "openai" also covers OpenAI-compatible servers
    model: str = "gpt-oss:20b"
    max_tokens: int = 16000
    structured_output_method: Literal["json_schema", "function_calling"] = "json_schema"
    max_anomalies_per_call: int = 25
    max_anomalies_to_reason: int = 50
    timeout_seconds: float = 300
    extra: dict[str, Any] = Field(default_factory=dict)
    # settings that only apply to one provider, e.g. {"openai": {"base_url": ..., "api_key": ...}}; used only when
    # that provider is selected, so switching provider never leaks another vendor's options
    provider_extra: dict[str, dict[str, Any]] = Field(default_factory=dict)


class SyntheticConfig(BaseModel):
    path: str = "data/synthetic"
    regenerate: bool = False
    seed: int = 42
    n_items: int = 40
    n_dcs: int = 4
    stores_per_dc: int = 6
    # ids are number-only strings, like the BigQuery tables: items 1001.., stores 1.., DCs 901..
    item_id_start: int = 1001
    store_id_start: int = 1
    dc_id_start: int = 901
    history_days: int = 120
    forecast_horizon_days: int = 28
    as_of_date: date | None = None
    anomaly_rates: dict[str, float] = Field(default_factory=dict)


class BigQueryConfig(BaseModel):
    project: str = ""
    dataset: str = ""
    location: str = "US"
    max_rows: int = 500_000
    tables: dict[str, str] = Field(default_factory=dict)
    columns: dict[str, dict[str, str]] = Field(default_factory=dict)
    # optional columns your tables have, e.g. {"safety_stock": ["date"]} for daily safety stock
    optional_columns: dict[str, list[str]] = Field(default_factory=dict)


class CsvConfig(BaseModel):
    path: str = "data/test"


class ProductionConfig(BaseModel):
    path: str = "data/production"     # real data as CSVs; kept out of git


class DataSourceConfig(BaseModel):
    type: str = "synthetic"                 # synthetic | csv | production | bigquery | "pkg.module:Class"
    synthetic: SyntheticConfig = Field(default_factory=SyntheticConfig)
    csv: CsvConfig = Field(default_factory=CsvConfig)
    production: ProductionConfig = Field(default_factory=ProductionConfig)
    bigquery: BigQueryConfig = Field(default_factory=BigQueryConfig)


class MetricsConfig(BaseModel):
    demand_lookback_days: int = 28
    forecast_accuracy_lookback_days: int = 28
    spike_window_days: int = 7
    overdue_grace_days: int = 2
    projection_horizon_days: int = 14
    overdue_assumed_arrival_days: int = 2
    safety_stock_lookback_days: int = 31   # daily safety stock: how far back to find the row in effect today
    # Item cross-reference (items.repl_group_id): one repl group holds several WMT items.
    # repl_group: store inventory, sales, forecast and out-of-stock are judged per repl group x store,
    #             DC rows stay per WMT item (DC -> store planning). item: ignore the cross-reference.
    store_item_grain: Literal["repl_group", "item"] = "repl_group"
    # DC run-out per WMT item: the repl group's forecast (summed over the stores a DC serves) is prorated to
    # each WMT item by its share of the group's actual store sales over the last dc_split_lookback_days.
    # A group with no sales at a DC's stores uses its network-wide shares; no sales anywhere -> equal split.
    dc_forecast_split: Literal["sales_share", "equal"] = "sales_share"
    dc_split_lookback_days: int = 28
    # Item validity / sourcing drops (optional tables item_validity, validity_items)
    validity_lookback_days: int = Field(default=15, ge=2)   # longest lead time (10) + a short drop, in days read
    validity_carry_days: int = Field(default=0, ge=0)   # also read N older days, for files that only list changes
    validity_missing_day: Literal["carry", "lost"] = "carry"   # item absent from a day's file: keep last status | lost
    validity_short_drop_days: int = 3         # a drop this short is expected to come back
    validity_assumed_drop_days: int = 3       # usual drop length for an item without earlier drops
    validity_intermittent_drops: int = 2      # this many drops in the lookback = intermittent
    validity_regained_days: int = 14          # "regained" for this many days after coming back, then "active"
    validity_default_lead_time_days: int = 3
    validity_blocks_plan_orders: bool = True  # planned orders due while the item can't be ordered don't count


class MCPConfig(BaseModel):
    transport: Literal["inprocess", "stdio", "http"] = "inprocess"
    http_url: str = "http://127.0.0.1:8100/mcp"
    host: str = "127.0.0.1"
    port: int = 8100
    stdio_command: list[str] = Field(default_factory=lambda: ["python", "-m", "scm_agents.mcp_server"])


class RuleConfig(BaseModel):
    name: str
    type: str | None = None          # registered rule type; defaults to ``name``
    class_path: str | None = None    # or an importable "module:Class"
    enabled: bool = True
    severity: Literal["low", "medium", "high", "critical"] = "medium"
    params: dict[str, Any] = Field(default_factory=dict)


class AgentConfig(BaseModel):
    enabled: bool = True
    class_path: str
    mode: Literal["local", "a2a"] = "local"
    url: str | None = None
    host: str = "127.0.0.1"
    port: int | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    rules: list[RuleConfig] = Field(default_factory=list)


class OrchestratorConfig(BaseModel):
    routing: Literal["llm", "keyword", "all"] = "llm"
    host: str = "127.0.0.1"
    port: int = 9100
    keyword_routes: dict[str, list[str]] = Field(default_factory=dict)
    # Regexes that pull ids out of a question. Group 1 holds one id or a list ("1001, 1002 and 1003");
    # every run of digits in it becomes an id.
    item_id_patterns: list[str] = Field(default_factory=lambda: [
        r"\b(?:items?|skus?|articles?|products?)\s*(?:#|no\.?|number|ids?)?\s*[:=]?\s*(\d+(?:\s*(?:,|&|/|and|or)\s*\d+)*)",
        r"\b(?:repl(?:enishment)?\.?\s*(?:groups?|grps?))\s*(?:#|no\.?|number|ids?)?\s*[:=]?\s*(\d+(?:\s*(?:,|&|/|and|or)\s*\d+)*)"])
    store_id_patterns: list[str] = Field(default_factory=lambda: [
        r"\b(?:stores?|shops?|outlets?)\s*(?:#|no\.?|number|ids?)?\s*[:=]?\s*(\d+(?:\s*(?:,|&|/|and|or)\s*\d+)*)"])
    dc_id_patterns: list[str] = Field(default_factory=lambda: [
        r"\b(?:dcs?|warehouses?|distribution\s+cent(?:er|re)s?)\s*(?:#|no\.?|number|ids?)?\s*[:=-]?\s*(\d+(?:\s*(?:,|&|/|and|or)\s*\d+)*)"])
    department_patterns: list[str] = Field(default_factory=lambda: [
        r"\b(?:departments?|depts?\.?)\s*(?:#|no\.?|number|ids?)?\s*[:=-]?\s*(\d+(?:\s*(?:,|&|/|and|or)\s*\d+)*)"])
    max_anomalies_in_answer: int = 40


class WebConfig(BaseModel):
    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = 8080
    open_browser: bool = True
    dashboard_cache_seconds: float = 300
    example_questions: list[str] = Field(default_factory=list)


class SupervisorConfig(BaseModel):
    log_dir: str = "logs"
    health_check_interval_seconds: float = 5
    health_check_timeout_seconds: float = 3
    startup_timeout_seconds: float = 60
    failure_threshold: int = 3
    restart_backoff_initial_seconds: float = 1
    restart_backoff_max_seconds: float = 60
    max_restarts: int = 10
    restart_window_seconds: float = 300


class AppConfig(BaseModel):
    app: AppSettings = Field(default_factory=AppSettings)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    data_source: DataSourceConfig = Field(default_factory=DataSourceConfig)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)
    mcp: MCPConfig = Field(default_factory=MCPConfig)
    agents: dict[str, AgentConfig] = Field(default_factory=dict)
    orchestrator: OrchestratorConfig = Field(default_factory=OrchestratorConfig)
    supervisor: SupervisorConfig = Field(default_factory=SupervisorConfig)
    web: WebConfig = Field(default_factory=WebConfig)

    def enabled_agents(self) -> dict[str, AgentConfig]:
        return {name: cfg for name, cfg in self.agents.items() if cfg.enabled}


# --------------------------------------------------------------------------- loading
def _expand_env(value: Any, environ: dict[str, str]) -> Any:
    if isinstance(value, str):
        def repl(m: re.Match[str]) -> str:
            return environ.get(m.group(1), m.group(2) if m.group(2) is not None else "")
        return _ENV_PATTERN.sub(repl, value)
    if isinstance(value, dict):
        return {k: _expand_env(v, environ) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v, environ) for v in value]
    return value


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base`` (dicts merge, everything else replaces)."""
    out = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def _env_overrides(environ: dict[str, str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, raw in environ.items():
        if not key.startswith(ENV_PREFIX):
            continue
        path = [p.lower() for p in key[len(ENV_PREFIX):].split("__") if p]
        if not path:
            continue
        node = result
        for part in path[:-1]:
            node = node.setdefault(part, {})
        node[path[-1]] = yaml.safe_load(raw) if raw != "" else ""
    return result


def load_config(
    *paths: str | Path,
    overrides: dict[str, Any] | None = None,
    environ: dict[str, str] | None = None,
    include_defaults: bool = True,
) -> AppConfig:
    """Load configuration from the packaged defaults, extra YAML files, env vars and ``overrides``."""
    data: dict[str, Any] = {}
    files = ([DEFAULT_CONFIG_PATH] if include_defaults else []) + [Path(p) for p in paths if p]
    for path in files:
        with open(path, encoding="utf-8") as fh:
            data = deep_merge(data, yaml.safe_load(fh) or {})
    env = dict(os.environ if environ is None else environ)
    data = _expand_env(data, env)
    data = deep_merge(data, _env_overrides(env))
    if overrides:
        data = deep_merge(data, overrides)
    return AppConfig.model_validate(data)
