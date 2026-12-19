"""Warehouse database connectors (DuckDB default, optional PostgreSQL)."""

from .connector import (
    CORE_PROTECTED_TABLES,
    DuckDBConnector,
    PostgresConnector,
    WarehouseConnector,
    get_connector,
)

__all__ = [
    "CORE_PROTECTED_TABLES",
    "DuckDBConnector",
    "PostgresConnector",
    "WarehouseConnector",
    "get_connector",
]
