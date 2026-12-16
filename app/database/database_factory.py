"""Database backend factory for local SQLite and production PostgreSQL."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from app.database.database_service import DatabaseService


class DatabaseConfigurationError(RuntimeError):
    """Raised when production database configuration is invalid."""


def normalize_database_url(database_url: str) -> str:
    """Expose URL normalization for configuration tests."""
    from app.database.postgres_database_service import normalize_database_url as normalize_postgres_url

    return normalize_postgres_url(database_url)


def create_database_service(config: Mapping[str, Any]):
    """Select PostgreSQL when DATABASE_URL is configured, otherwise local SQLite."""
    database_url = config.get("DATABASE_URL")

    if database_url:
        from app.database.postgres_database_service import PostgreSQLDatabaseService

        return PostgreSQLDatabaseService(str(database_url))

    production = bool(config.get("SESSION_COOKIE_SECURE"))
    if production:
        raise DatabaseConfigurationError(
            "Production requires DATABASE_URL; SQLite fallback is disabled."
        )

    database_path = Path(config["DATABASE_PATH"])
    return DatabaseService(database_path)
