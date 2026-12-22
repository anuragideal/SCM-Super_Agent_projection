# SCM Super Agent

A plug-and-play, multi-agent system for supply chain monitoring.

* **Specialist agents** (Inventory, Safety Stock, Forecast, Sourcing) each pull records at **item**, **item × store** or **item × DC** level, detect anomalies with configurable rules, and use an LLM to explain the likely root cause and recommend an action.
* Agents read data **only through an MCP server** (tools such as `get_inventory_position`), so the data backend can change from synthetic CSVs to **BigQuery** without touching agent code.
* Agents talk to each other, and the **super agent** talks to them, over **A2A** (agent-to-agent protocol). Each agent can run in-process or as its own A2A service.
* Everything (LLM provider and model, thresholds, rules, data source, transports, which agents exist) is set in **YAML / environment variables**.

```
                         ┌──────────────────────────┐
     question ─────────▶ │ Super agent (LangGraph)  │  plan ─▶ dispatch ─▶ synthesize
                         └───────────┬──────────────┘
                     A2A (or local)  │  parallel calls
          ┌──────────────────────────┼───────────────────────────┐
          ▼                          ▼                           ▼
 ┌─────────────────┐       ┌───────────────────┐       ┌─────────────────┐
 │ Inventory agent │◀─A2A─▶│ Safety stock agent│◀─A2A─▶│ Forecast agent  │   each one:
 └────────┬────────┘       └─────────┬─────────┘       └────────┬────────┘   fetch ─▶ detect ─▶ consult peers ─▶ reason ─▶ report
          │                MCP tools │                          │              (MCP)    (rules)      (A2A)          (LLM)
          └──────────────────────────┼──────────────────────────┘
                                     ▼
                          ┌─────────────────────┐
                          │ MCP data server     │  get_inventory_position, get_in_transit_shipments,
                          │ SupplyChainViews    │  get_safety_stock_position, get_forecast_accuracy ...
                          └──────────┬──────────┘
                                     ▼
                         DataSource: synthetic CSV │ BigQuery │ your own
```

## Why LangGraph (and not plain LangChain)

LangGraph is built on LangChain, so this is not either/or. We use **LangGraph for control flow** and **LangChain for model access**.

| Need in this project | LangChain alone | LangGraph |
|---|---|---|
| Fixed, auditable agent pipeline (fetch → detect → consult peers → reason → report) | Chains/LCEL are linear; branching and loops get awkward | Explicit state graph with typed state and conditional edges (e.g. skip the LLM when nothing is anomalous) |
| Multi-agent orchestration (route, fan out in parallel, merge) | Legacy `AgentExecutor` is a single ReAct loop | Graph nodes for plan / dispatch / synthesize; sub-graphs per agent |
| Deterministic numbers, LLM only for reasoning | ReAct agents let the model decide which tools to call, which is harder to test and audit | Data fetching and rule evaluation are plain nodes; the LLM is one node with structured output |
| Production features | Limited | Checkpointing, human-in-the-loop interrupts, streaming of node updates, retries |
| Provider independence | `init_chat_model` | Same (we use LangChain's `init_chat_model` inside LangGraph nodes) |

In short: LangChain gives us provider-agnostic models and structured output; LangGraph gives us the stateful, branching, multi-agent control flow and the hooks (checkpointing, interrupts) a supply chain workflow needs as it grows.

## Quick start

### One command: start everything, auto-restart on crash

```bash
pip install -r requirements.txt   # exact tested versions (or: pip install -e ".[dev,bigquery]")
python main.py                 # MCP server + 4 agents + super agent + web UI; opens http://127.0.0.1:8080
python main.py --no-llm        # same, rule-based explanations (no API key)
python main.py -i              # also a question prompt in the terminal
python main.py --no-browser    # don't open the browser automatically
```

**Web UI** (http://127.0.0.1:8080, no login; it only listens on your own machine):
* **Chat** - ask a question in plain English. The answer shows which agents ran, counts by severity, the
  summary, and a findings table you can filter, expand (cause, action, numbers) and download as CSV.
  Example questions and your recent questions are on the left. "AI explanations" switches the LLM on or off per question.
* **Leadership dashboard** - the same dashboard as `scm-agents leadership-report`, built live; Refresh rebuilds it.
* The status pill shows whether every service is up. The UI talks to the super agent over A2A, so it keeps
  working while the supervisor restarts an agent. Settings: the `web` section of `config/default.yaml`.

`main.py` runs a supervisor. It starts each service as its own process, waits until it answers a
health check, and restarts it if it crashes or stops answering (backoff 1s, 2s, 4s ... up to 60s;
a service that needs more than 10 restarts in 5 minutes is left stopped and marked FAILED).
At the `scm>` prompt type a question, or `status`, `logs inventory`, `quit`. Logs go to `logs/<service>.log`.
Ctrl+C stops everything cleanly. Tune it in the `supervisor` section of `config/default.yaml`.

### Individual commands

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,bigquery]"

scm-agents generate-data                      # synthetic data + answer key in data/synthetic/
scm-agents list-agents                        # agents, rules and parameters from config

# rule-based run (no API key needed)
scm-agents run-agent inventory --level item_store --no-llm
scm-agents run-agent inventory --level item_dc --no-llm
scm-agents ask "Why are stores served by DC 901 out of stock?" --no-llm

# with LLM reasoning (any OpenAI-compatible endpoint; defaults to a local Ollama server)
export LLM_BASE_URL=https://your-llm-endpoint/v1 LLM_API_KEY=... LLM_MODEL=...   # see .env.example
scm-agents run-agent inventory --level item_dc --output reports/inventory_dc.json
scm-agents ask "Which items are over-forecast and overstocked at DC 902?"

scm-agents leadership-report                  # leadership dashboard -> reports/leadership.html

pytest                                        # no network or API key needed
```

### Run every agent as its own A2A service

```bash
scm-agents serve-mcp                                             # MCP data server on :8100 (HTTP)
scm-agents serve-all  --config config/a2a.yaml                   # agents on :9101-9104, super agent on :9100
scm-agents ask "Stockouts at DC 902 stores?" --config config/a2a.yaml   # client calls agents over A2A
curl http://127.0.0.1:9101/.well-known/agent-card.json           # A2A agent card
```

Or run one agent per process/container: `scm-agents serve-agent inventory --config config/a2a.yaml`.

## Levels

| Level | Grain | Notes |
|---|---|---|
| `item` | item across the network | stores + DCs summed; network demand = sum of store sales |
| `item_store` | item × store | a DC id in `--locations` means "the stores served by that DC" |
| `item_dc` | item × DC | DC demand = sum of its stores; includes share of its stores below safety stock |

## What each agent detects

| Agent | Rules (all configurable in `config/default.yaml`) |
|---|---|
| Inventory | negative on-hand, stockout with stock in transit, stockout with nothing inbound, **projected stockout** (day-by-day: stock + arriving shipments - forecast), overdue in-transit, overstock (days of supply), phantom inventory (stock but no sales), DC heavy while its stores are below safety stock, plus a zero-code threshold rule |
| Safety stock | inventory position below safety stock, safety stock too low / too high vs. `z·√(LT·σd² + d²·σLT²)` |
| Forecast | forecast bias, high WAPE, demand spike vs. baseline |
| Sourcing | validity / sourcing active, lost, regained or intermittent; out of stock after a short validity drop; stock that won't last until a lost item can be ordered and delivered again. Needs the optional `item_validity` table ([section 14](docs/how-it-works.md)) |

**Every rule and number is explained in plain English in [docs/how-it-works.md](docs/how-it-works.md)**, including a worked projected-stockout example and the definitions behind the leadership dashboard.

When the Inventory agent finds, for example, a stockout, it **consults the Safety Stock, Forecast and Sourcing agents** (over A2A when they are remote) for the same item-locations and gives their findings to the LLM, so the explanation can separate planning causes (low safety stock, under-forecast) from execution causes (late shipment, receiving error).

## Configuration

`config/default.yaml` holds every parameter. Override in three ways:

```bash
scm-agents run-agent inventory --config my_overrides.yaml          # extra YAML files, merged in order
scm-agents run-agent inventory --set llm.model=gpt-oss:120b       # one-off override
export SCM__LLM__PROVIDER=openai SCM__LLM__MODEL=gpt-...          # env vars, `__` = nesting
```

Key sections: `llm` (provider, model, endpoint, batching), `data_source` (synthetic or BigQuery tables/column mapping), `metrics` (lookback windows), `mcp` (inprocess / stdio / http), `agents` (class, mode local/a2a, params, rules), `orchestrator` (routing llm/keyword/all).

### LLM

Models are created with LangChain's `init_chat_model`, so any supported provider works (`openai`, `azure_openai`, `google_vertexai`, `bedrock_converse`, ...). The default is the `openai` provider pointed at an OpenAI-compatible endpoint, with structured output (`json_schema`). The endpoint, key and model come from `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL` (see `.env.example`); out of the box they point at a local Ollama server running `gpt-oss:20b`, with a placeholder key. Provider-specific options live under `llm.provider_extra.<provider>` so they only apply when that provider is selected.

**Open-weight models, on your own machine:** `config/local-llm.yaml` points the agents at any OpenAI-compatible local server (Ollama, LM Studio, vLLM, llama.cpp):

```bash
ollama pull gpt-oss:20b
python main.py --config config/local-llm.yaml
python main.py --config config/local-llm.yaml --set llm.model=granite4.1:8b   # another model (name as `ollama list` shows it)
``` If the LLM is disabled or a call fails, agents fall back to the rule's own explanation and report the error in `errors`.

### Switching to BigQuery

```yaml
data_source:
  type: bigquery
  bigquery:
    project: my-gcp-project
    dataset: supply_chain
    tables: {inventory_snapshot: fct_inventory_snapshot, sales_history: fct_sales_daily, ...}
    columns:                       # optional: physical -> logical column names
      inventory_snapshot: {qty_on_hand: on_hand, store_nbr: location_id}
```

Authenticate with `gcloud auth application-default login`. Queries are parameterised (`IN UNNEST(@ids)`), never string-built. The logical schema every source must return is in `src/scm_agents/data/base.py` (`SCHEMA`).

## Extending (plug-and-play)

**New rule, no code** – add to an agent's `rules` in YAML:

```yaml
- name: very_late_shipments
  type: threshold
  severity: high
  params: {column: max_days_overdue, op: ">=", value: 10}
```

**New rule, with code** – subclass `AnomalyRule`, decorate with `@register_rule("my_rule")` (or reference it with `class_path`).

**New agent** – subclass `BaseAgent`, implement `fetch()`, and add it to config:

```python
class ReplenishmentAgent(BaseAgent):
    agent_type = "replenishment"
    description = "Checks open orders against projected need."
    skills = [SkillSpec(id="repl", name="Replenishment check", description="...")]

    async def fetch(self, request, level):
        return await self.call_tool_df("get_inventory_position", level=level.value,
                                       item_ids=request.item_ids, location_ids=request.location_ids)
```

```yaml
agents:
  replenishment:
    class_path: my_pkg.agents:ReplenishmentAgent
    rules: [...]
```

It automatically gets MCP tools, LLM reasoning, peer consultation, an A2A server/agent card and a place in the super agent's routing. `tests/test_plugins.py` shows a full example.

**New data backend** – subclass `DataSource`, implement `fetch()` and `as_of_date()`, set `data_source.type: my_pkg.sources:SnowflakeSource`.

## Project layout

```
main.py                      one-command launcher (runs the supervisor)
config/default.yaml          all parameters
config/a2a.yaml              overlay: agents as remote A2A services, MCP over HTTP
src/scm_agents/
  config.py                  typed config (pydantic), YAML + env layering
  core/models.py             Level, AgentRequest, AgentResponse, Anomaly, SkillSpec
  core/base_agent.py         BaseAgent (LangGraph template) and AgentProtocol
  core/rules.py              AnomalyRule, ThresholdRule, rule registry
  core/llm.py                chat model factory, LLMReasoner (structured output, batching, fallback)
  core/runtime.py            composition root: wires gateway, LLM, agents, peers, super agent
  data/                      DataSource, synthetic generator, BigQuery source, SupplyChainViews
  mcp_server/                FastMCP server (tools) and MCPToolGateway (inprocess/stdio/http)
  a2a_layer/                 A2A server wrapper + RemoteA2AAgent client
  agents/                    inventory, safety_stock, forecast, sourcing (+ their rules)
  orchestrator/              SuperAgent (plan, dispatch, synthesize)
  reporting/                 leadership snapshot (KPIs, DC scorecard, outlook, top actions) + HTML dashboard
  web/                       browser UI: chat API (to the super agent over A2A), dashboard, status page
  supervisor.py              starts every service, health checks, auto-restart with backoff
  cli.py                     scm-agents command
tests/                       data, rules, recall vs injected problems, MCP, A2A, orchestrator, plug-ins, supervisor, web UI
```

## Synthetic data

`scm-agents generate-data` builds items, stores, DCs, 120 days of sales, forecasts, safety stock policy, inventory snapshot and in-transit shipments, and injects problems at the rates in `anomaly_rates` so every rule has something to find. Only the business tables are written; the list of injected problems stays in memory for the automated tests (for example ≥ 80% recall for stockouts, negative on-hand and overdue shipments).

**Your own test data:** put `items.csv`, `locations.csv`, `sales_history.csv`, `forecast.csv`, `inventory_snapshot.csv`, `in_transit.csv` and `safety_stock.csv` (same columns as the generated files) in a folder and run `python main.py --set data_source.type=csv --set data_source.csv.path=<folder>`. The folder is read as-is and never overwritten. Sizes, seed, date and anomaly rates are under `data_source.synthetic`. Ids are number-only strings like BigQuery's: items `1001`-`1040`, stores `1`-`18`, DCs `901`-`903`. The data is rebuilt automatically when those settings change.

Questions name ids in plain words ("stock level of item 1003 at store 1", "stores served by DC 901"); the patterns are `orchestrator.item_id_patterns`, `store_id_patterns` and `dc_id_patterns`. Unknown ids are reported ("Item 953 is not in the data") instead of falling back to a full scan, and questions about specific item-locations also return their current position (on hand, in transit, days of supply, ...).
