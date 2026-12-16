"""One-command launcher with auto-restart.

Starts every component as its own process, in order, and keeps them running:

    1. MCP data server            (HTTP, port mcp.port)
    2. each enabled agent         (A2A server on agents.<name>.port)
    3. super agent                (A2A server on orchestrator.port)

Every ``supervisor.health_check_interval_seconds`` it checks each process:

* the process exited (crash, killed)            -> restart it
* it is running but its health check failed
  ``failure_threshold`` times in a row (hung)   -> kill and restart it

Restarts wait with exponential backoff (1s, 2s, 4s ... up to ``restart_backoff_max_seconds``). A service that
needs more than ``max_restarts`` restarts within ``restart_window_seconds`` is marked FAILED and left
stopped, so a broken config does not spin forever; the others keep running. Ctrl+C stops everything cleanly.

Usage:  python main.py [--interactive] [--config my.yaml] [--set key=value ...]
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import signal
import socket
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from scm_agents.cli import _parse_set
from scm_agents.config import AppConfig, load_config

log = logging.getLogger("scm_agents.supervisor")


@dataclass
class Service:
    name: str
    args: list[str]                      # arguments after ``python -m scm_agents.cli``
    health_url: str
    stage: int                           # start order: lower first
    proc: asyncio.subprocess.Process | None = None
    state: str = "stopped"               # stopped | starting | running | restarting | failed
    restarts: deque = field(default_factory=deque)   # timestamps of recent restarts
    total_restarts: int = 0
    consecutive_failures: int = 0
    backoff: float = 0.0
    started_at: float = 0.0
    log_file: Any = None


class Supervisor:
    def __init__(self, config: AppConfig, passthrough: list[str], python: str = sys.executable):
        self.cfg = config
        self.s = config.supervisor
        self.python = python
        self.passthrough = passthrough
        self.log_dir = Path(self.s.log_dir)
        self.services = self._plan()
        self._stopping = asyncio.Event()
        self._http = httpx.AsyncClient(timeout=self.s.health_check_timeout_seconds)

    # ------------------------------------------------------------------ plan
    def _plan(self) -> list[Service]:
        """Build the service list. Every child gets the same config plus overrides that wire them over HTTP/A2A."""
        cfg = self.cfg
        wiring = ["--set", "mcp.transport=http"]
        for name in cfg.enabled_agents():
            wiring += ["--set", f"agents.{name}.mode=a2a"]
        common = self.passthrough + wiring
        mcp_url = f"http://{cfg.mcp.host}:{cfg.mcp.port}/mcp"
        services = [Service("mcp", ["serve-mcp", "--transport", "http", *common], mcp_url, stage=0)]
        for name, a in cfg.enabled_agents().items():
            url = (a.url or f"http://{a.host}:{a.port}").rstrip("/")
            services.append(Service(name, ["serve-agent", name, *common], f"{url}/.well-known/agent-card.json", stage=1))
        o = cfg.orchestrator
        services.append(Service("super_agent", ["serve-super", *common],
                                f"http://{o.host}:{o.port}/.well-known/agent-card.json", stage=2))
        if cfg.web.enabled:
            w = cfg.web
            services.append(Service("web", ["serve-web", *common], f"http://{w.host}:{w.port}/api/health", stage=3))
        return services

    # ------------------------------------------------------------------ process control
    async def _spawn(self, svc: Service) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        if svc.log_file is None or svc.log_file.closed:
            svc.log_file = open(self.log_dir / f"{svc.name}.log", "ab", buffering=0)
        svc.log_file.write(f"\n===== start {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n".encode())
        src = str(Path(__file__).resolve().parents[1])  # make scm_agents importable even if not pip-installed
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8",
               "PYTHONPATH": os.pathsep.join(p for p in (src, os.environ.get("PYTHONPATH")) if p)}
        svc.proc = await asyncio.create_subprocess_exec(
            self.python, "-m", "scm_agents.cli", *svc.args,
            stdout=svc.log_file, stderr=asyncio.subprocess.STDOUT, env=env,
        )
        svc.state = "starting"
        svc.started_at = time.monotonic()
        svc.consecutive_failures = 0
        log.info("started %-13s pid=%s", svc.name, svc.proc.pid)

    def ports_in_use(self) -> list[tuple[str, str]]:
        """Services whose port already has something listening (often an earlier run still going)."""
        busy = []
        for svc in self.services:
            u = urlparse(svc.health_url)
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.settimeout(0.5)
                if sock.connect_ex((u.hostname, u.port)) == 0:
                    busy.append((svc.name, f"{u.hostname}:{u.port}"))
        return busy

    def last_log_lines(self, svc: Service, n: int = 6) -> list[str]:
        """The last ``n`` lines the service wrote since its latest start (usually the error)."""
        path = self.log_dir / f"{svc.name}.log"
        if not path.exists():
            return []
        text = path.read_text(encoding="utf-8", errors="replace").split("===== start")[-1]
        lines = [l.rstrip() for l in text.splitlines()[1:] if l.strip()]
        return lines[-n:]

    async def _stop(self, svc: Service, timeout: float = 10) -> None:
        proc = svc.proc
        if proc is None or proc.returncode is not None:
            return
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()

    async def healthy(self, svc: Service) -> bool:
        if svc.proc is None or svc.proc.returncode is not None:
            return False
        try:
            r = await self._http.get(svc.health_url)
            # the MCP endpoint answers plain GETs with 4xx; any HTTP answer means it is serving
            return r.status_code < 500 if svc.name == "mcp" else r.status_code == 200
        except httpx.HTTPError:
            return False

    async def _wait_healthy(self, svc: Service) -> bool:
        deadline = time.monotonic() + self.s.startup_timeout_seconds
        while time.monotonic() < deadline and not self._stopping.is_set():
            if await self.healthy(svc):
                svc.state = "running"
                return True
            if svc.proc and svc.proc.returncode is not None:
                return False
            await asyncio.sleep(0.5)
        return False

    async def _restart(self, svc: Service, reason: str) -> None:
        now = time.monotonic()
        while svc.restarts and now - svc.restarts[0] > self.s.restart_window_seconds:
            svc.restarts.popleft()
        if len(svc.restarts) >= self.s.max_restarts:
            svc.state = "failed"
            await self._stop(svc)
            log.error("%s FAILED: %d restarts within %ss (last reason: %s). See %s",
                      svc.name, len(svc.restarts), self.s.restart_window_seconds, reason,
                      self.log_dir / f"{svc.name}.log")
            return
        # doubles with each recent restart; resets once old restarts fall out of the window
        svc.backoff = min(self.s.restart_backoff_max_seconds,
                          self.s.restart_backoff_initial_seconds * 2 ** len(svc.restarts))
        svc.state = "restarting"
        log.warning("%s %s -> restarting in %.0fs", svc.name, reason, svc.backoff)
        await self._stop(svc)
        try:
            await asyncio.wait_for(self._stopping.wait(), svc.backoff)
            return  # shutting down
        except asyncio.TimeoutError:
            pass
        svc.restarts.append(time.monotonic())
        svc.total_restarts += 1
        await self._spawn(svc)
        if await self._wait_healthy(svc):
            log.info("%s is back up", svc.name)

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        for stage in sorted({s.stage for s in self.services}):
            group = [s for s in self.services if s.stage == stage]
            for svc in group:
                await self._spawn(svc)
            results = await asyncio.gather(*(self._wait_healthy(s) for s in group))
            for svc, ok in zip(group, results):
                if not ok:
                    log.warning("%s did not become healthy within %ss; the monitor will keep trying",
                                svc.name, self.s.startup_timeout_seconds)

    async def monitor(self) -> None:
        while not self._stopping.is_set():
            for svc in self.services:
                if svc.state in ("failed", "restarting") or self._stopping.is_set():
                    continue
                if svc.proc is None or svc.proc.returncode is not None:
                    code = svc.proc.returncode if svc.proc else None
                    tail = self.last_log_lines(svc)
                    if tail:
                        log.warning("%s exited (code %s). Last lines of %s:\n    %s", svc.name, code,
                                    self.log_dir / f"{svc.name}.log", "\n    ".join(tail))
                    asyncio.create_task(self._restart(svc, f"exited (code {code})"))
                    continue
                if await self.healthy(svc):
                    svc.state = "running"
                    svc.consecutive_failures = 0
                    if time.monotonic() - svc.started_at > self.s.restart_window_seconds:
                        svc.backoff = 0  # stable again: reset backoff
                    continue
                in_grace = time.monotonic() - svc.started_at < self.s.startup_timeout_seconds
                if not in_grace:
                    svc.consecutive_failures += 1
                    if svc.consecutive_failures >= self.s.failure_threshold:
                        asyncio.create_task(self._restart(svc, "failed health checks"))
            try:
                await asyncio.wait_for(self._stopping.wait(), self.s.health_check_interval_seconds)
            except asyncio.TimeoutError:
                pass

    async def shutdown(self) -> None:
        self._stopping.set()
        log.info("stopping all services ...")
        for stage in sorted({s.stage for s in self.services}, reverse=True):
            await asyncio.gather(*(self._stop(s) for s in self.services if s.stage == stage))
        for s in self.services:
            s.state = "stopped" if s.state != "failed" else "failed"
            if s.log_file and not s.log_file.closed:
                s.log_file.close()
        await self._http.aclose()

    def request_stop(self) -> None:
        self._stopping.set()

    def status_table(self) -> str:
        lines = [f"{'service':14s} {'state':11s} {'pid':>7s} {'restarts':>8s}  health"]
        for s in self.services:
            pid = str(s.proc.pid) if s.proc and s.proc.returncode is None else "-"
            lines.append(f"{s.name:14s} {s.state:11s} {pid:>7s} {s.total_restarts:>8d}  {s.health_url}")
        return "\n".join(lines)


# ---------------------------------------------------------------------- interactive console
HELP = """Type a question for the super agent, or:
  status   show services        logs NAME   last lines of a service log
  help     this text             quit        stop everything"""


async def _console(sup: Supervisor, cfg: AppConfig, no_llm: bool) -> None:
    from scm_agents.a2a_layer.client import RemoteA2AAgent
    from scm_agents.core.models import AgentRequest

    o = cfg.orchestrator
    agent = RemoteA2AAgent("super_agent", f"http://{o.host}:{o.port}")
    print("\n" + HELP)
    try:
        while not sup._stopping.is_set():
            try:
                line = (await asyncio.to_thread(input, "\nscm> ")).strip()
            except EOFError:
                break
            if not line:
                continue
            cmd, _, arg = line.partition(" ")
            if cmd in ("quit", "exit"):
                break
            if cmd == "help":
                print(HELP)
            elif cmd == "status":
                print(sup.status_table())
            elif cmd == "logs":
                path = sup.log_dir / f"{arg or 'super_agent'}.log"
                print("".join(path.read_text(errors="replace").splitlines(True)[-30:]) if path.exists() else f"no {path}")
            else:
                try:
                    resp = await agent.run(AgentRequest(question=line, reason_with_llm=not no_llm))
                    print("\n" + resp.summary)
                    if resp.errors:
                        print("\nnotes:", *resp.errors, sep="\n  ")
                except Exception as exc:  # the super agent may be restarting
                    print(f"super agent not reachable ({type(exc).__name__}: {exc}). Try 'status'.")
    finally:
        await agent.aclose()
        sup.request_stop()


# ---------------------------------------------------------------------- entry point
async def run(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="main.py", description="Start the MCP server, all agents and the super agent, "
                                 "and restart any that stop.")
    ap.add_argument("--config", action="append", default=[], help="extra YAML config (repeatable)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value")
    ap.add_argument("--interactive", "-i", action="store_true", help="open a prompt to ask the super agent questions")
    ap.add_argument("--no-llm", action="store_true", help="rule-based explanations only")
    ap.add_argument("--no-browser", action="store_true", help="don't open the web UI in a browser")
    args = ap.parse_args(argv)

    sets = list(args.set) + (["llm.enabled=false"] if args.no_llm else [])
    cfg = load_config(*args.config, overrides=_parse_set(sets))
    logging.basicConfig(level=cfg.app.log_level, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "mcp", "a2a"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if cfg.data_source.type == "csv":  # check the folder up front so a bad path is one clear error
        from scm_agents.data.synthetic import CsvDataSource

        try:
            CsvDataSource(cfg.data_source.csv.path)
        except FileNotFoundError as exc:
            log.error("Test data folder problem: %s", exc)
            raise SystemExit(1)
    if cfg.data_source.type == "synthetic":  # build test data once up front, not in every child
        from scm_agents.data.synthetic import SyntheticDataSource

        SyntheticDataSource(cfg.data_source.synthetic)
        sets = [s for s in sets if not s.startswith("data_source.synthetic.regenerate")] + \
            ["data_source.synthetic.regenerate=false"]

    passthrough = [x for c in args.config for x in ("--config", c)] + [x for s in sets for x in ("--set", s)]
    sup = Supervisor(cfg, passthrough)

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, sup.request_stop)
        except (NotImplementedError, RuntimeError):  # Windows: Ctrl+C arrives as KeyboardInterrupt
            pass

    busy = sup.ports_in_use()
    if busy:
        log.error("These ports are already in use, probably by an earlier run that is still going:\n    %s\n"
                  "Stop it first (close that terminal or press Ctrl+C there), or change the ports with --set, "
                  "e.g. --set mcp.port=8200", "\n    ".join(f"{n:13s} {hp}" for n, hp in busy))
        await sup._http.aclose()
        raise SystemExit(1)

    try:
        await sup.start()
        print("\n" + sup.status_table())
        o = cfg.orchestrator
        print(f"\nSuper agent: http://{o.host}:{o.port}   logs: {sup.log_dir}/   Ctrl+C to stop")
        if cfg.web.enabled:
            ui = f"http://{cfg.web.host}:{cfg.web.port}"
            print(f"Web UI:      {ui}   <- open this in your browser")
            if cfg.web.open_browser and not args.no_browser:
                import webbrowser

                try:
                    webbrowser.open(ui)
                except Exception:  # no browser available (server, container)
                    pass
        tasks = [asyncio.create_task(sup.monitor())]
        if args.interactive:
            tasks.append(asyncio.create_task(_console(sup, cfg, args.no_llm)))
        await sup._stopping.wait()
        for t in tasks:
            t.cancel()
    finally:
        await sup.shutdown()
        print(sup.status_table())


def main(argv: list[str] | None = None) -> None:
    try:
        asyncio.run(run(argv))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
