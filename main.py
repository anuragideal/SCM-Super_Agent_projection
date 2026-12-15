"""Start the whole SCM super agent with one command.

    python main.py                 # MCP server + every agent + super agent, auto-restarted
    python main.py -i              # same, plus a prompt to ask the super agent questions
    python main.py -i --no-llm     # without the AI model (rule-based explanations)
    python main.py --config my.yaml --set llm.model=gpt-oss:120b

Each service runs in its own process; one that crashes or stops answering health checks is
restarted automatically. Settings: the `supervisor` section of config/default.yaml.
Logs: logs/<service>.log. Stop with Ctrl+C.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # works without `pip install -e .` too

from scm_agents.supervisor import main  # noqa: E402

if __name__ == "__main__":
    main()
