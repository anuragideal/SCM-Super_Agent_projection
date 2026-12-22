"""FastMCP server: every agent reads data only through these tools.

Run standalone:  ``python -m scm_agents.mcp_server --transport http``  (or ``stdio``)
"""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from scm_agents.config import AppConfig
from scm_agents.core.models import Level
from scm_agents.core.utils import df_to_records
from scm_agents.data import DataSource, SupplyChainViews, create_data_source


def _envelope(views: SupplyChainViews, df, **meta: Any) -> dict[str, Any]:
    return {"as_of": views.as_of.isoformat(), "count": int(len(df)), **meta, "records": df_to_records(df)}


def build_mcp_server(config: AppConfig, source: DataSource | None = None) -> FastMCP:
    source = source or create_data_source(config)
    views = SupplyChainViews(source, config.metrics)
    mcp = FastMCP(
        "scm-data",
        instructions="Supply chain data tools: inventory, in-transit, safety stock and forecast accuracy "
        "at item, item_store or item_dc level.",
        host=config.mcp.host,
        port=config.mcp.port,
    )

    @mcp.tool()
    def get_inventory_position(
        level: str = "item_store", item_ids: list[str] | None = None, location_ids: list[str] | None = None
    ) -> dict[str, Any]:
        """On-hand, in-transit (with overdue quantity), allocated, on-order, demand, safety stock and
        days of supply. level: item | item_store | item_dc."""
        df = views.inventory_position(Level(level), item_ids, location_ids)
        return _envelope(views, df, level=level)

    @mcp.tool()
    def get_projected_stockouts(
        level: str = "item_store",
        item_ids: list[str] | None = None,
        location_ids: list[str] | None = None,
        horizon_days: int | None = None,
    ) -> dict[str, Any]:
        """Day-by-day projection of stock (on hand + arriving shipments - forecast demand) over the horizon:
        projected stockout day/date, units short, first day below safety stock, next receipt day."""
        df = views.projected_stockouts(Level(level), item_ids, location_ids, horizon_days)
        return _envelope(views, df, level=level, horizon_days=horizon_days or config.metrics.projection_horizon_days)

    @mcp.tool()
    def get_in_transit_shipments(
        item_ids: list[str] | None = None, location_ids: list[str] | None = None, overdue_only: bool = False
    ) -> dict[str, Any]:
        """Open shipments into stores/DCs with ETA and days overdue."""
        return _envelope(views, views.in_transit_detail(item_ids, location_ids, overdue_only))

    @mcp.tool()
    def get_safety_stock_position(
        level: str = "item_store",
        item_ids: list[str] | None = None,
        location_ids: list[str] | None = None,
        default_service_level: float = 0.95,
    ) -> dict[str, Any]:
        """Configured vs recommended safety stock, service level, lead time and coverage."""
        df = views.safety_stock_position(Level(level), item_ids, location_ids, default_service_level)
        return _envelope(views, df, level=level)

    @mcp.tool()
    def get_forecast_accuracy(
        level: str = "item_store", item_ids: list[str] | None = None, location_ids: list[str] | None = None
    ) -> dict[str, Any]:
        """Forecast bias, WAPE, recent demand spike ratio and next 28 day forecast."""
        df = views.forecast_accuracy(Level(level), item_ids, location_ids)
        return _envelope(views, df, level=level)

    @mcp.tool()
    def get_item_validity(
        level: str = "item_store",
        item_ids: list[str] | None = None,
        location_ids: list[str] | None = None,
        horizon_days: int | None = None,
    ) -> dict[str, Any]:
        """Item validity and sourcing status (active, lost, regained, intermittent), recent drops, and whether
        stock lasts until new supply can land. Without item_ids: the items of the validity start file."""
        df = views.validity.position(Level(level), item_ids, location_ids, horizon_days)
        return _envelope(views, df, level=level, validity_loaded=views.validity.loaded)

    @mcp.tool()
    def get_locations(location_type: str | None = None) -> dict[str, Any]:
        """Store / DC master data with the DC that serves each store."""
        df = views.locations()
        if location_type:
            df = df[df.location_type == location_type]
        return _envelope(views, df)

    @mcp.tool()
    def get_items(item_ids: list[str] | None = None, departments: list[str] | None = None) -> dict[str, Any]:
        """Item master data: name, category, vendor lead time, plus chamber, department, repl group and
        vendor when the item file has them. ``departments`` returns the items of those department numbers.
        An id in ``item_ids`` may also be a repl group number: its WMT items are returned."""
        from scm_agents.data.base import TableName

        filters: dict[str, Any] = {}
        if departments:
            filters["department"] = [str(d) for d in departments]
        df = source.fetch(TableName.ITEMS, filters)
        if item_ids:
            ids = {str(i) for i in item_ids}
            hit = df.item_id.isin(ids)
            if "repl_group_id" in df.columns:
                hit |= df.repl_group_id.isin(ids)
            df = df[hit]
        return _envelope(views, df)

    @mcp.tool()
    def get_data_health() -> dict[str, Any]:
        """Which data source is connected and its business date."""
        return source.health()

    return mcp
