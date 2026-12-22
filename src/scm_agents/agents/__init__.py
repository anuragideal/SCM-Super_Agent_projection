"""Specialist agents. Importing this package registers their rules."""

from scm_agents.agents.forecast import ForecastAgent
from scm_agents.agents.inventory import InventoryAgent
from scm_agents.agents.safety_stock import SafetyStockAgent
from scm_agents.agents.sourcing import SourcingAgent

__all__ = ["ForecastAgent", "InventoryAgent", "SafetyStockAgent", "SourcingAgent"]
