"""``python -m scm_agents.mcp_server [--config file.yaml] [--transport stdio|http]``"""

from __future__ import annotations

import argparse
import logging

from scm_agents.config import load_config
from scm_agents.mcp_server.server import build_mcp_server


def main() -> None:
    ap = argparse.ArgumentParser(description="SCM data MCP server")
    ap.add_argument("--config", action="append", default=[])
    ap.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    args = ap.parse_args()
    cfg = load_config(*args.config)
    logging.basicConfig(level=cfg.app.log_level)
    server = build_mcp_server(cfg)
    server.run(transport="streamable-http" if args.transport == "http" else "stdio")


if __name__ == "__main__":
    main()
