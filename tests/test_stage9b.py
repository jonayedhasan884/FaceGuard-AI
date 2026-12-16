import os

import pytest

from app import create_app
from app.database.database_factory import (
    DatabaseConfigurationError,
    create_database_service,
    normalize_database_url,
)
from app.database.database_service import DatabaseService, DatabaseConnectionError
from app.database.postgres_database_service import PostgreSQLDatabaseService
from config import Config, ProductionConfig


class Stage9TestConfig:
    BASE_DIR = __import__("pathlib").Path(__file__).resolve().parents[1]
    APP_DIR = BASE_DIR / "app"
    MODEL_CHECKPOINT_PATH = BASE_DIR / "models" / "best_efficientnet_b0.pth"
    DATABASE_PATH = BASE_DIR / "tmp" / "stage9.db"
    TEMP_UPLOAD_DIR = BASE_DIR / "tmp" / "stage9_uploads"
    DATABASE_URL = None
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024
    ALLOWED_IMAGE_EXTENSIONS = frozenset({"jpg", "jpeg", "png", "webp"})
    ALLOWED_IMAGE_MIME_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})
    UPLOAD_RETENTION_MINUTES = 60
    SECRET_KEY = "stage9-test-secret"
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = False
    WTF_CSRF_ENABLED = True
    TESTING = True
    DEBUG = False


def test_local_sqlite_is_default(tmp_path):
    Stage9TestConfig.DATABASE_PATH = tmp_path / "local.db"
    Stage9TestConfig.TEMP_UPLOAD_DIR = tmp_path / "uploads"

    app = create_app(Stage9TestConfig)

    assert isinstance(app.extensions["database"], DatabaseService)


def test_postgres_url_selection_isolated():
    service = create_database_service(
        {
            "DATABASE_URL": "postgres://stage9:secret@localhost:5432/faceguard",
            "SESSION_COOKIE_SECURE": True,
            "DATABASE_PATH": "tmp/unused.db",
        }
    )

    assert isinstance(service, PostgreSQLDatabaseService)
    assert service.database_url.startswith("postgresql://")


def test_render_postgres_url_is_normalized():
    assert normalize_database_url("postgres://user:pass@host/db") == "postgresql://user:pass@host/db"
    assert normalize_database_url("postgresql://user:pass@host/db") == "postgresql://user:pass@host/db"


def test_invalid_postgres_scheme_is_rejected():
    with pytest.raises(ValueError, match="DATABASE_URL"):
        normalize_database_url("mysql://host/db")


def test_production_requires_database_url():
    config = dict()
    config["DATABASE_URL"] = None
    config["SESSION_COOKIE_SECURE"] = True
    config["DATABASE_PATH"] = "tmp/unused.db"

    with pytest.raises(DatabaseConfigurationError, match="DATABASE_URL"):
        create_database_service(config)


def test_production_config_requires_secret(monkeypatch):
    monkeypatch.setattr(ProductionConfig, "SECRET_KEY", None)

    with pytest.raises(RuntimeError, match="Production SECRET_KEY"):
        create_app(ProductionConfig)


def test_production_config_enforces_secure_cookies(monkeypatch):
    monkeypatch.setattr(ProductionConfig, "SECRET_KEY", "test-only-production-secret")
    monkeypatch.setattr(ProductionConfig, "DATABASE_URL", "postgresql://invalid:invalid@127.0.0.1:1/unused")

    from app.database.database_factory import create_database_service

    # Use the factory/URL normalization only; never connect to a real database.
    service = create_database_service(
        {
            "DATABASE_URL": "postgresql://invalid:invalid@127.0.0.1:1/unused",
            "SESSION_COOKIE_SECURE": True,
            "DATABASE_PATH": "tmp/unused.db",
        }
    )
    assert isinstance(service, PostgreSQLDatabaseService)
    assert ProductionConfig.SESSION_COOKIE_SECURE is True


def test_postgres_connection_failure_is_wrapped(monkeypatch):
    service = PostgreSQLDatabaseService("postgresql://invalid:invalid@127.0.0.1:1/unused")

    with pytest.raises(DatabaseConnectionError):
        service.initialize()


def test_wsgi_module_export(monkeypatch):
    import app as app_package

    sentinel = object()
    calls = []

    def fake_create_app(config_object=None):
        calls.append(config_object)
        return sentinel

    monkeypatch.setattr(app_package, "create_app", fake_create_app)

    from importlib import util
    from pathlib import Path

    spec = util.spec_from_file_location("faceguard_wsgi_test", Path("wsgi.py"))
    module = util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    assert module.app is sentinel
    assert calls == [ProductionConfig]


def test_development_config_allows_sqlite(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    app = create_app(Config)
    assert isinstance(app.extensions["database"], DatabaseService)
