"""Command line entry point: ``scm-agents <command>``.

    scm-agents generate-data                      # (re)build synthetic CSVs
    scm-agents run-agent inventory --level item_dc
    scm-agents ask "Why are stores served by DC 901 out of item 1003?"
    scm-agents leadership-report                  # leadership dashboard -> reports/leadership.html
    scm-agents serve-mcp --transport http         # MCP data server
    scm-agents serve-agent inventory              # one agent as an A2A server
    scm-agents serve-all                          # all agents + super agent as A2A servers (one process)
    scm-agents launch -i                          # every service in its own process, auto-restarted
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any

import yaml

from scm_agents.config import AppConfig, load_config
from scm_agents.core.models import AgentRequest, AgentResponse, Level

log = logging.getLogger("scm_agents")


def _parse_set(items: list[str]) -> dict[str, Any]:
    """``--set llm.model=gpt-oss:120b`` -> nested dict."""
    out: dict[str, Any] = {}
    for item in items:
        key, _, raw = item.partition("=")
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return out


def _config(args) -> AppConfig:
    overrides = _parse_set(args.set)
    if getattr(args, "no_llm", False):
        overrides.setdefault("llm", {})["enabled"] = False
    cfg = load_config(*args.config, overrides=overrides)
    logging.basicConfig(level=cfg.app.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("mcp", "httpx", "mcp.server.lowlevel.server"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return cfg


def _ids(value: str | None) -> list[str] | None:
    return [v.strip() for v in value.split(",") if v.strip()] if value else None


def _print_response(resp: AgentResponse, limit: int) -> None:
    print(f"\n=== {resp.agent} | level={resp.level.value} | records={resp.records_analyzed} | "
          f"anomalies={len(resp.anomalies)} {resp.counts_by_severity()}")
    print(resp.summary)
    for a in resp.anomalies[:limit]:
        where = f"{a.item_id} @ {a.location_id}" if a.location_id else str(a.item_id)
        print(f"\n- [{a.severity.value.upper()}] {a.rule}: {where}\n  {a.message}")
        if a.root_cause:
            print(f"  cause : {a.root_cause}")
        if a.explanation:
            print(f"  why   : {a.explanation}")
        if a.recommended_action:
            print(f"  action: {a.recommended_action}")
        if a.confidence is not None:
            print(f"  confidence: {a.confidence:.2f} ({a.reasoned_by})")
    if len(resp.anomalies) > limit:
        print(f"\n... {len(resp.anomalies) - limit} more (use --output to save all)")
    if resp.errors:
        print("\nerrors:", *resp.errors, sep="\n  ")


def _save(path: str | None, payload: Any) -> None:
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        print(f"\nSaved to {path}")


# --------------------------------------------------------------------------- commands
def cmd_generate(args) -> None:
    from scm_agents.data.synthetic import SyntheticDataGenerator

    cfg = _config(args)
    tables = SyntheticDataGenerator(cfg.data_source.synthetic).write(cfg.data_source.synthetic.path)
    for name, df in tables.items():
        print(f"{name:20s} {len(df):>8,d} rows")
    print("\nPlanted anomalies:\n" + tables["planted_anomalies"].rule.value_counts().to_string())


async def _run_agent(args) -> None:
    from scm_agents.core.runtime import AgentRuntime

    cfg = _config(args)
    async with AgentRuntime(cfg) as rt:
        if args.agent not in rt.agents:
            sys.exit(f"Unknown agent {args.agent}. Enabled: {list(rt.agents)}")
        req = AgentRequest(level=Level(args.level) if args.level else None, item_ids=_ids(args.items),
                           location_ids=_ids(args.locations), question=args.question,
                           reason_with_llm=not args.no_llm, params={"consult_peers": not args.no_peers})
        resp = await rt.agents[args.agent].run(req)
    _print_response(resp, args.limit)
    _save(args.output, resp.model_dump(mode="json"))


async def _ask(args) -> None:
    from scm_agents.core.runtime import AgentRuntime

    cfg = _config(args)
    async with AgentRuntime(cfg) as rt:
        kwargs: dict[str, Any] = {"reason_with_llm": not args.no_llm}
        if args.level:
            kwargs["level"] = Level(args.level)
        if args.agents:
            kwargs["params"] = {"agents": _ids(args.agents)}
        out = await rt.super_agent.ask(args.question, **kwargs)
    print(f"routing: {out['routing']}")
    for t in out["plan"]:
        print(f"  -> {t['agent']} level={t['level']} items={t['item_ids']} locations={t['location_ids']}")
    print("\n" + out["answer"])
    if out["errors"]:
        print("\nerrors:", *out["errors"], sep="\n  ")
    _save(args.output, out)


async def _leadership(args) -> None:
    from scm_agents.core.llm import build_chat_model
    from scm_agents.core.runtime import AgentRuntime
    from scm_agents.reporting.html import render_leadership_html
    from scm_agents.reporting.snapshot import build_snapshot, executive_summary, llm_executive_summary

    cfg = _config(args)
    use_llm = cfg.llm.enabled and not args.no_llm
    async with AgentRuntime(cfg) as rt:
        snap = await build_snapshot(rt, reason_with_llm=use_llm, top_n=args.top)
    summary = executive_summary(snap)
    if use_llm:
        try:
            summary = await llm_executive_summary(build_chat_model(cfg.llm), snap)
        except Exception as exc:  # keep the template summary
            snap["errors"].append(f"summary llm: {type(exc).__name__}: {exc}")
    snap["executive_summary"] = summary
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_leadership_html(snap, summary, args.title), encoding="utf-8")
    print(summary)
    print(f"\nDashboard written to {out}")
    _save(args.json, snap)


def cmd_serve_mcp(args) -> None:
    from scm_agents.mcp_server.server import build_mcp_server

    cfg = _config(args)
    build_mcp_server(cfg).run(transport="streamable-http" if args.transport == "http" else "stdio")


async def _serve(apps: list[tuple[str, Any, str, int]]) -> None:
    import uvicorn

    servers = []
    for label, app, host, port in apps:
        print(f"{label:14s} http://{host}:{port}")
        servers.append(uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning")))
    await asyncio.gather(*(s.serve() for s in servers))


async def _serve_agent(args) -> None:
    from scm_agents.a2a_layer.server import build_a2a_app
    from scm_agents.core.runtime import AgentRuntime

    cfg = _config(args)
    acfg = cfg.agents[args.agent]
    port = args.port or acfg.port
    url = acfg.url or f"http://{acfg.host}:{port}"
    async with AgentRuntime(cfg, force_local={args.agent}) as rt:
        await _serve([(args.agent, build_a2a_app(rt.agents[args.agent], url), acfg.host, port)])


async def _serve_super(args) -> None:
    """The super agent alone, reaching every specialist over A2A at its configured url."""
    from scm_agents.a2a_layer.client import RemoteA2AAgent
    from scm_agents.a2a_layer.server import build_a2a_app
    from scm_agents.orchestrator.super_agent import SuperAgent

    cfg = _config(args)
    remote = {n: RemoteA2AAgent(n, a.url or f"http://{a.host}:{a.port}") for n, a in cfg.enabled_agents().items()}
    o = cfg.orchestrator
    await _serve([("super_agent", build_a2a_app(SuperAgent(cfg, remote), f"http://{o.host}:{o.port}"), o.host, o.port)])


async def _serve_web(args) -> None:
    """Browser UI + chatbot. Talks to the super agent over A2A, so start the agents first (main.py does)."""
    from scm_agents.web.app import build_web_app

    cfg = _config(args)
    w = cfg.web
    await _serve([("web UI", build_web_app(cfg), w.host, args.port or w.port)])


async def _serve_all(args) -> None:
    """Every agent as its own A2A server; agents reach each other and the super agent reaches them over A2A."""
    from scm_agents.a2a_layer.client import RemoteA2AAgent
    from scm_agents.a2a_layer.server import build_a2a_app
    from scm_agents.core.runtime import AgentRuntime
    from scm_agents.orchestrator.super_agent import SuperAgent

    cfg = _config(args)
    names = set(cfg.enabled_agents())
    async with AgentRuntime(cfg, force_local=names, peers_via_a2a=True) as rt:
        apps = []
        for name, agent in rt.agents.items():
            acfg = cfg.agents[name]
            apps.append((name, build_a2a_app(agent, acfg.url), acfg.host, acfg.port))
        remote = {n: RemoteA2AAgent(n, cfg.agents[n].url) for n in names}
        sup = SuperAgent(cfg, remote)
        o = cfg.orchestrator
        apps.append(("super_agent", build_a2a_app(sup, f"http://{o.host}:{o.port}"), o.host, o.port))
        await _serve(apps)


def cmd_list(args) -> None:
    import scm_agents.agents  # noqa: F401
    from scm_agents.core.rules import registered_rules

    cfg = _config(args)
    for name, a in cfg.agents.items():
        state = "enabled" if a.enabled else "disabled"
        print(f"{name:14s} {state:9s} mode={a.mode:6s} {a.class_path}")
        for r in a.rules:
            print(f"    rule {r.name:24s} {r.severity:8s} {'on' if r.enabled else 'off'} {r.params}")
    print("\nregistered rule types:", ", ".join(sorted(registered_rules())))


# --------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="scm-agents", description="Supply chain super agent")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", action="append", default=[], help="extra YAML config (repeatable)")
    common.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override any config value, e.g. --set llm.model=gpt-oss:120b")
    sub = ap.add_subparsers(dest="command", required=True)

    sub.add_parser("generate-data", parents=[common], help="write synthetic data").set_defaults(func=cmd_generate)
    sub.add_parser("list-agents", parents=[common], help="show agents and rules").set_defaults(func=cmd_list)

    p = sub.add_parser("run-agent", parents=[common], help="run one agent")
    p.add_argument("agent")
    p.add_argument("--level", choices=[lv.value for lv in Level])
    p.add_argument("--items", help="comma separated item ids")
    p.add_argument("--locations", help="comma separated store / DC ids")
    p.add_argument("--question")
    p.add_argument("--no-llm", action="store_true", help="rule-based explanations only")
    p.add_argument("--no-peers", action="store_true", help="do not consult other agents")
    p.add_argument("--limit", type=int, default=15)
    p.add_argument("--output", help="write the full JSON response here")
    p.set_defaults(func=lambda a: asyncio.run(_run_agent(a)))

    p = sub.add_parser("ask", parents=[common], help="ask the super agent")
    p.add_argument("question")
    p.add_argument("--level", choices=[lv.value for lv in Level])
    p.add_argument("--agents", help="force these agents (comma separated)")
    p.add_argument("--no-llm", action="store_true")
    p.add_argument("--output")
    p.set_defaults(func=lambda a: asyncio.run(_ask(a)))

    p = sub.add_parser("leadership-report", parents=[common], help="KPI dashboard (HTML) for leadership")
    p.add_argument("--output", default="reports/leadership.html")
    p.add_argument("--json", help="also save the snapshot as JSON")
    p.add_argument("--title", default="Supply chain health")
    p.add_argument("--top", type=int, default=10, help="number of top actions")
    p.add_argument("--no-llm", action="store_true")
    p.set_defaults(func=lambda a: asyncio.run(_leadership(a)))

    p = sub.add_parser("serve-mcp", parents=[common], help="run the MCP data server")
    p.add_argument("--transport", choices=["http", "stdio"], default="http")
    p.set_defaults(func=cmd_serve_mcp)

    p = sub.add_parser("serve-agent", parents=[common], help="serve one agent over A2A")
    p.add_argument("agent")
    p.add_argument("--port", type=int)
    p.set_defaults(func=lambda a: asyncio.run(_serve_agent(a)))

    p = sub.add_parser("serve-super", parents=[common], help="serve the super agent over A2A")
    p.set_defaults(func=lambda a: asyncio.run(_serve_super(a)))

    p = sub.add_parser("serve-web", parents=[common], help="serve the browser UI and chatbot")
    p.add_argument("--port", type=int)
    p.set_defaults(func=lambda a: asyncio.run(_serve_web(a)))

    p = sub.add_parser("launch", help="start everything with auto-restart (same as python main.py)",
                       add_help=False)
    p.set_defaults(func=None)

    p = sub.add_parser("serve-all", parents=[common], help="serve all agents + super agent over A2A")
    p.set_defaults(func=lambda a: asyncio.run(_serve_all(a)))
    return ap


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "launch":  # supervisor has its own options
        from scm_agents.supervisor import main as launch

        return launch(argv[1:])
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
