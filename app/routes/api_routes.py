"""FaceGuard HTTP API routes."""

from __future__ import annotations

import time
from pathlib import Path

from flask import Blueprint, current_app, jsonify, request, session

from app.services.face_verification_service import (
    FaceVerificationError,
)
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


def _run_pad_check(image):
    """Run the existing Haar detector and EfficientNet PAD model."""
    model = current_app.extensions.get("pad_model")
    detector = current_app.extensions.get("face_detector")

    if model is None:
        raise RuntimeError("The Anti-Spoofing model is not available.")
    if detector is None:
        raise RuntimeError("The face detector is not available.")

    detection = detector.detect_and_crop(image)
    if detection.face_image is None:
        raise NoFaceDetectedError("No valid face was detected.")

    return model.predict(detection.face_image)


def _record_failed_verification(user_id: int, reason: str) -> None:
    """Store a failed verification attempt in its separate history."""
    current_app.extensions["database"].insert_face_verification(
        user_id=user_id,
        result="Not Verified",
        similarity=None,
        reason=reason,
    )


@api_blueprint.get("/face/status")
@api_login_required
def face_enrollment_status():
    """Return whether the signed-in user has enrolled a face."""
    database = current_app.extensions["database"]
    embedding = database.get_face_embedding(int(session["user_id"]))

    return jsonify({"enrolled": embedding is not None}), 200


@api_blueprint.post("/face/enroll")
@api_login_required
def face_enroll():
    """Enroll one live face after explicit biometric-data consent."""
    if request.form.get("consent") != "true":
        return error_response(
            "CONSENT_REQUIRED",
            "Consent is required before storing a face embedding.",
            400,
        )

    if "image" not in request.files:
        return error_response("MISSING_IMAGE", "An image file is required.", 400)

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

        pad_result = _run_pad_check(image)
        if pad_result["predicted_label"] != "Live":
            return jsonify({
                "enrolled": False,
                "pad_result": pad_result["predicted_label"],
                "message": "Enrollment rejected because the image was classified as Spoof.",
            }), 422

        service = current_app.extensions["face_verification_service"]
        face_result = service.extract_embedding(image)

        current_app.extensions["database"].save_face_embedding(
            int(session["user_id"]),
            face_result.embedding,
        )

        return jsonify({
            "enrolled": True,
            "pad_result": "Live",
            "embedding_dimension": len(face_result.embedding),
            "message": "Face enrollment completed successfully.",
        }), 200

    except UploadValidationError as exc:
        return error_response("INVALID_UPLOAD", str(exc), 400)
    except (NoFaceDetectedError, MultipleFacesDetectedError, FaceVerificationError) as exc:
        return error_response("FACE_NOT_ACCEPTED", str(exc), 422)
    except RuntimeError as exc:
        current_app.logger.exception("Face enrollment service unavailable")
        return error_response("SERVICE_UNAVAILABLE", str(exc), 503)
    except Exception:
        current_app.logger.exception("Face enrollment failed")
        return error_response("ENROLLMENT_FAILED", "Face enrollment could not be completed.", 500)
    finally:
        cleanup_upload(saved_path)


@api_blueprint.post("/face/verify")
@api_login_required
def face_verify():
    """Run PAD first, then compare the live face with the enrolled identity."""
    if "image" not in request.files:
        return error_response("MISSING_IMAGE", "An image file is required.", 400)

    user_id = int(session["user_id"])
    database = current_app.extensions["database"]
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

        try:
            pad_result = _run_pad_check(image)
        except (NoFaceDetectedError, MultipleFacesDetectedError) as exc:
            _record_failed_verification(user_id, str(exc))
            return error_response("FACE_NOT_ACCEPTED", str(exc), 422)

        if pad_result["predicted_label"] != "Live":
            _record_failed_verification(user_id, "Spoof detected by Anti-Spoofing model.")
            return jsonify({
                "verified": False,
                "result": "Not Verified",
                "reason": "Spoof detected",
                "pad_result": "Spoof",
                "similarity": None,
            }), 200

        registered_embedding = database.get_face_embedding(user_id)
        if registered_embedding is None:
            _record_failed_verification(user_id, "Face is not enrolled.")
            return error_response(
                "FACE_NOT_ENROLLED",
                "Please enroll your face before verification.",
                409,
            )

        service = current_app.extensions["face_verification_service"]
        try:
            submitted = service.extract_embedding(image)
            comparison = service.compare_embeddings(
                registered_embedding,
                submitted.embedding,
            )
        except FaceVerificationError as exc:
            _record_failed_verification(user_id, str(exc))
            return error_response("FACE_NOT_ACCEPTED", str(exc), 422)

        result = "Verified" if comparison.verified else "Not Verified"
        history_id = database.insert_face_verification(
            user_id=user_id,
            result=result,
            similarity=comparison.similarity,
            reason=None if comparison.verified else "Face similarity below threshold.",
        )

        return jsonify({
            "verification_id": history_id,
            "verified": comparison.verified,
            "result": result,
            "pad_result": "Live",
            "similarity": round(comparison.similarity, 6),
            "threshold": comparison.threshold,
        }), 200

    except UploadValidationError as exc:
        return error_response("INVALID_UPLOAD", str(exc), 400)
    except RuntimeError:
        current_app.logger.exception("Face verification service unavailable")
        return error_response("SERVICE_UNAVAILABLE", "A required model or service is unavailable.", 503)
    except Exception:
        current_app.logger.exception("Face verification failed")
        return error_response("VERIFICATION_FAILED", "Face verification could not be completed.", 500)
    finally:
        cleanup_upload(saved_path)


@api_blueprint.get("/face/history")
@api_login_required
def face_verification_history():
    """Return only the signed-in user's face verification attempts."""
    try:
        page = int(request.args.get("page", "1"))
        per_page = int(request.args.get("per_page", "20"))
    except ValueError:
        return error_response(
            "INVALID_PAGINATION",
            "page and per_page must be integers.",
            400,
        )

    if page < 1 or per_page < 1:
        return error_response(
            "INVALID_PAGINATION",
            "page and per_page must be positive.",
            400,
        )

    data = current_app.extensions["database"].list_face_verifications(
        user_id=int(session["user_id"]),
        page=page,
        per_page=per_page,
    )
    return jsonify(data), 200
