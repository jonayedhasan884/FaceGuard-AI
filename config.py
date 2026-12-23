"""Application configuration for FaceGuard AI."""

import os
from pathlib import Path


class Config:
    """Shared configuration using paths relative to the project root."""

    BASE_DIR = Path(__file__).resolve().parent
    APP_DIR = BASE_DIR / "app"

    MODEL_CHECKPOINT_PATH = BASE_DIR / "models" / "best_efficientnet_b0.pth"
    DATABASE_PATH = APP_DIR / "database" / "faceguard.db"
    TEMP_UPLOAD_DIR = (
        Path("/tmp/faceguard/uploads")
        if os.environ.get("VERCEL") == "1"
        else BASE_DIR / "tmp" / "uploads"
    )

    MAX_CONTENT_LENGTH = 16 * 1024 * 1024
    ALLOWED_IMAGE_EXTENSIONS = frozenset({"jpg", "jpeg", "png", "webp"})
    ALLOWED_IMAGE_MIME_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})
    UPLOAD_RETENTION_MINUTES = int(os.environ.get("UPLOAD_RETENTION_MINUTES", "60"))
    DATABASE_URL = os.environ.get("DATABASE_URL")
    FACE_VERIFICATION_THRESHOLD = float(os.environ.get("FACE_VERIFICATION_THRESHOLD", "0.50"))

    TEMP_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    SECRET_KEY = os.environ.get("SECRET_KEY", "faceguard-development-only-key")
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = os.environ.get("COOKIE_SECURE", "0") == "1"
    PERMANENT_SESSION_LIFETIME = int(os.environ.get("SESSION_LIFETIME_SECONDS", "28800"))
    WTF_CSRF_TIME_LIMIT = None
    DEBUG = os.environ.get("FLASK_DEBUG", "0") == "1"
    TESTING = False


class DevelopmentConfig(Config):
    """Development defaults. Never use development settings in production."""

    DEBUG = True


class TestingConfig(Config):
    """Configuration intended for automated tests."""

    TESTING = True
    DEBUG = False


class ProductionConfig(Config):
    """Production settings; SECRET_KEY and DATABASE_URL must be supplied."""

    DEBUG = False
    SECRET_KEY = os.environ.get("SECRET_KEY")
    DATABASE_URL = os.environ.get("DATABASE_URL")
    SESSION_COOKIE_SECURE = True
    WTF_CSRF_SSL_STRICT = True
    WTF_CSRF_SSL_STRICT = True
