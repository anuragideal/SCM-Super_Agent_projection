"""Data access layer: pluggable sources (synthetic, BigQuery, ...) and shared analytic views."""

from scm_agents.data.base import DataSource, TableName
from scm_agents.data.factory import create_data_source
from scm_agents.data.views import SupplyChainViews

__all__ = ["DataSource", "TableName", "SupplyChainViews", "create_data_source"]
