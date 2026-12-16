"""FaceGuard HTTP API routes."""

from __future__ import annotations

import time
from pathlib import Path

from flask import Blueprint, current_app, jsonify, request, session

from app.services.face_detection_service import (
    MultipleFacesDetectedError,
    NoFaceDetectedError,
)
from app.services.upload_service import (
    UploadValidationError,
    cleanup_expired_uploads,
    cleanup_upload,
    validate_and_save_upload,
)


api_blueprint = Blueprint("api", __name__, url_prefix="/api")


def api_login_required(view):
    from functools import wraps

    @wraps(view)
    def wrapped(*args, **kwargs):
        if session.get("user_id") is None:
            return error_response("UNAUTHORIZED", "Authentication is required.", 401)
        return view(*args, **kwargs)

    return wrapped


def error_response(code: str, message: str, status: int):
    return jsonify({"error": {"code": code, "message": message}}), status


@api_blueprint.get("/health")
def health_check():
    database = current_app.extensions.get("database")
    model = current_app.extensions.get("pad_model")
    detector = current_app.extensions.get("face_detector")

    database_ready = False
    try:
        database_ready = database is not None
        if database_ready:
            database.list_predictions(per_page=1)
    except Exception:
        database_ready = False

    model_ready = model is not None
    detector_ready = detector is not None

    ready = database_ready and model_ready and detector_ready
    payload = {
        "status": "ready" if ready else "degraded",
        "service": "FaceGuard AI",
        "database_ready": database_ready,
        "model_ready": model_ready,
        "face_detector_ready": detector_ready,
    }
    if not model_ready:
        payload["model_error"] = current_app.extensions.get("model_error")

    return jsonify(payload), 200 if ready else 503


@api_blueprint.post("/predict")
@api_login_required
def predict():
    if "image" not in request.files:
        return error_response("MISSING_IMAGE", "An image file is required.", 400)

    model = current_app.extensions.get("pad_model")
    if model is None:
        return error_response(
            "MODEL_NOT_READY",
            "The trained model is not available. Copy the checkpoint to models/best_efficientnet_b0.pth.",
            503,
        )

    upload_dir = Path(current_app.config["TEMP_UPLOAD_DIR"])
    saved_path = None

    try:
        cleanup_expired_uploads(
            upload_dir,
            int(current_app.config["UPLOAD_RETENTION_MINUTES"]),
        )
        saved_path, image = validate_and_save_upload(
            request.files["image"],
            upload_dir,
            frozenset(current_app.config["ALLOWED_IMAGE_EXTENSIONS"]),
            frozenset(current_app.config["ALLOWED_IMAGE_MIME_TYPES"]),
            int(current_app.config["MAX_CONTENT_LENGTH"]),
        )

        started = time.perf_counter()
        detector = current_app.extensions["face_detector"]
        detection = detector.detect_and_crop(image)

        if detection.face_image is None:
            return error_response("FACE_NOT_DETECTED", "No valid face was detected.", 422)

        prediction = model.predict(detection.face_image)
        processing_time_ms = (time.perf_counter() - started) * 1000.0

        record = {
            **prediction,
            "processing_time_ms": processing_time_ms,
            "input_source": "upload",
        }
        prediction_id = current_app.extensions["database"].insert_prediction(
            record,
            user_id=int(session["user_id"]),
        )

        prediction_record = current_app.extensions["database"].get_prediction(
            prediction_id,
            user_id=int(session["user_id"]),
        )

        return jsonify(
            {
                "prediction_id": prediction_id,
                "predicted_class": prediction["predicted_class"],
                "predicted_label": prediction["predicted_label"],
                "confidence": prediction["confidence"],
                "probabilities": prediction["probabilities"],
                "processing_time_ms": round(processing_time_ms, 3),
                "timestamp": prediction_record["timestamp"] if prediction_record else None,
            }
        ), 200

    except UploadValidationError as exc:
        return error_response("INVALID_UPLOAD", str(exc), 400)
    except NoFaceDetectedError as exc:
        return error_response("FACE_NOT_DETECTED", str(exc), 422)
    except MultipleFacesDetectedError as exc:
        return error_response("MULTIPLE_FACES", str(exc), 422)
    except Exception:
        current_app.logger.exception("Prediction request failed")
        return error_response("PREDICTION_FAILED", "The image could not be processed.", 500)
    finally:
        cleanup_upload(saved_path)


@api_blueprint.get("/history")
@api_login_required
def history():
    try:
        page = int(request.args.get("page", "1"))
        per_page = int(request.args.get("per_page", "20"))
    except ValueError:
        return error_response("INVALID_PAGINATION", "page and per_page must be integers.", 400)

    if page < 1 or per_page < 1:
        return error_response("INVALID_PAGINATION", "page and per_page must be positive.", 400)

    data = current_app.extensions["database"].list_predictions(
        page,
        per_page,
        user_id=int(session["user_id"]),
    )
    return jsonify(data), 200


@api_blueprint.get("/history/<int:prediction_id>")
@api_login_required
def history_detail(prediction_id: int):
    record = current_app.extensions["database"].get_prediction(
        prediction_id,
        user_id=int(session["user_id"]),
    )
    if record is None:
        return error_response("NOT_FOUND", "Prediction record was not found.", 404)
    return jsonify(record), 200
