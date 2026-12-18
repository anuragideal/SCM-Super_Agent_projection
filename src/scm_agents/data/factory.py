"""Build the configured data source."""

from __future__ import annotations

from scm_agents.config import AppConfig
from scm_agents.core.utils import import_from_path
from scm_agents.data.base import DataSource


def create_data_source(config: AppConfig) -> DataSource:
    kind = config.data_source.type
    if kind == "synthetic":
        from scm_agents.data.synthetic import SyntheticDataSource

        return SyntheticDataSource(config.data_source.synthetic)
    if kind == "csv":
        from scm_agents.data.synthetic import CsvDataSource

        return CsvDataSource(config.data_source.csv.path)
    if kind == "production":  # real data saved as CSVs, read the same way as the test data
        from scm_agents.data.synthetic import CsvDataSource

        src = CsvDataSource(config.data_source.production.path)
        src.name = "production"
        return src
    if kind == "bigquery":
        from scm_agents.data.bigquery import BigQueryDataSource

        return BigQueryDataSource(config.data_source.bigquery)
    cls = import_from_path(kind)  # custom plug-in: "my_pkg.sources:SnowflakeSource"
    if not issubclass(cls, DataSource):
        raise TypeError(f"{kind} is not a DataSource subclass")
    return cls(config.data_source)
