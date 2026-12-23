"""FaceGuard AI application package and app factory."""

from __future__ import annotations

import os
from pathlib import Path

from flask import Flask, jsonify
from flask_wtf.csrf import CSRFProtect

from app.database.database_factory import create_database_service
from app.routes.api_routes import api_blueprint
from app.services.face_detection_service import HaarFaceDetector
from app.services.face_verification_service import FaceVerificationService
from app.services.model_service import EfficientNetPadModel, ModelLoadingError
from config import Config, ProductionConfig


def create_app(config_object: type[Config] | None = None) -> Flask:
    """Create and configure the Flask application."""
    app = Flask(__name__)

    if config_object is None:
        environment = (
            os.environ.get("FLASK_ENV", "").lower()
            or os.environ.get("APP_ENV", "").lower()
        )
        config_object = ProductionConfig if environment == "production" else Config

    app.config.from_object(config_object)

    if app.config.get("SESSION_COOKIE_SECURE") and not app.config.get("SECRET_KEY"):
        raise RuntimeError("Production SECRET_KEY must be set through the environment.")

    upload_dir = Path(app.config["TEMP_UPLOAD_DIR"])
    upload_dir.mkdir(parents=True, exist_ok=True)

    database = create_database_service(app.config)
    database.initialize()

    model = None
    model_error = None
    try:
        model = EfficientNetPadModel(app.config["MODEL_CHECKPOINT_PATH"])
    except ModelLoadingError as exc:
        model_error = str(exc)

    app.extensions["database"] = database
    app.extensions["pad_model"] = model
    app.extensions["model_error"] = model_error
    app.extensions["face_detector"] = HaarFaceDetector()
    app.extensions["face_verification_service"] = FaceVerificationService(
        threshold=float(app.config.get("FACE_VERIFICATION_THRESHOLD", 0.50))
    )

    CSRFProtect(app)

    from app.routes.auth_routes import auth_blueprint
    from app.routes.page_routes import page_blueprint

    app.register_blueprint(api_blueprint)
    app.register_blueprint(auth_blueprint)
    app.register_blueprint(page_blueprint)

    @app.errorhandler(413)
    def request_too_large(_error):
        return jsonify({"error": {"code": "FILE_TOO_LARGE", "message": "The upload exceeds the 16 MB size limit."}}), 413

    return app
