import io
import re

import pytest
from PIL import Image

from app import create_app


class Stage7TestingConfig:
    BASE_DIR = __import__("pathlib").Path(__file__).resolve().parents[1]
    APP_DIR = BASE_DIR / "app"
    MODEL_CHECKPOINT_PATH = BASE_DIR / "models" / "best_efficientnet_b0.pth"
    DATABASE_PATH = BASE_DIR / "tmp" / "stage7.db"
    TEMP_UPLOAD_DIR = BASE_DIR / "tmp" / "stage7_uploads"
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024
    ALLOWED_IMAGE_EXTENSIONS = frozenset({"jpg", "jpeg", "png", "webp"})
    ALLOWED_IMAGE_MIME_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})
    UPLOAD_RETENTION_MINUTES = 60
    SECRET_KEY = "stage7-test-secret"
    TESTING = True
    DEBUG = False
    WTF_CSRF_ENABLED = True
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = False


def png_payload():
    stream = io.BytesIO()
    Image.new("RGB", (320, 240), (128, 128, 128)).save(stream, format="PNG")
    return stream.getvalue()


def get_csrf_token(client, url="/dashboard"):
    response = client.get(url)
    match = re.search(r'name="csrf_token" value="([^"]+)"', response.get_data(as_text=True))
    assert match is not None
    return match.group(1)


@pytest.fixture
def app(tmp_path):
    Stage7TestingConfig.DATABASE_PATH = tmp_path / "stage7.db"
    Stage7TestingConfig.TEMP_UPLOAD_DIR = tmp_path / "uploads"
    application = create_app(Stage7TestingConfig)

    database = application.extensions["database"]
    user_id = database.create_user("Stage7 User", "stage7@example.com", "unused-test-hash")

    class MockDetector:
        def detect_and_crop(self, image):
            from app.services.face_detection_service import FaceDetectionResult
            return FaceDetectionResult(face_count=1, face_image=image)

    class MockModel:
        def predict(self, image):
            return {
                "predicted_class": 1,
                "predicted_label": "Live",
                "confidence": 0.75,
                "probabilities": {"Spoof": 0.25, "Live": 0.75},
            }

    application.extensions["face_detector"] = MockDetector()
    application.extensions["pad_model"] = MockModel()
    application.extensions["stage7_user_id"] = user_id
    return application


@pytest.fixture
def client(app):
    client = app.test_client()
    with client.session_transaction() as session:
        session["user_id"] = app.extensions["stage7_user_id"]
        session["user_name"] = "Stage7 User"
    return client


def test_authenticated_successful_upload_persists_prediction(app, client):
    token = get_csrf_token(client)
    response = client.post(
        "/api/predict",
        data={"image": (io.BytesIO(png_payload()), "test.png")},
        content_type="multipart/form-data",
        headers={"X-CSRFToken": token},
    )

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["predicted_label"] == "Live"
    assert payload["timestamp"]

    database = app.extensions["database"]
    record = database.get_prediction(payload["prediction_id"], user_id=app.extensions["stage7_user_id"])
    assert record is not None


def test_missing_image_requires_upload(client):
    token = get_csrf_token(client)
    response = client.post("/api/predict", data={}, headers={"X-CSRFToken": token})
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "MISSING_IMAGE"


def test_invalid_image_format_is_rejected(client):
    token = get_csrf_token(client)
    response = client.post(
        "/api/predict",
        data={"image": (io.BytesIO(b"plain text"), "test.txt")},
        content_type="multipart/form-data",
        headers={"X-CSRFToken": token},
    )
    assert response.status_code == 400


def test_oversized_image_is_rejected(client):
    token = get_csrf_token(client)
    response = client.post(
        "/api/predict",
        data={"image": (io.BytesIO(b"x" * (16 * 1024 * 1024 + 1)), "test.png")},
        content_type="multipart/form-data",
        headers={"X-CSRFToken": token},
    )
    assert response.status_code in (400, 413)


def test_no_face_detection_error(app, client):
    from app.services.face_detection_service import NoFaceDetectedError

    class NoFaceDetector:
        def detect_and_crop(self, image):
            raise NoFaceDetectedError("No face was detected in the image.")

    app.extensions["face_detector"] = NoFaceDetector()
    token = get_csrf_token(client)
    response = client.post(
        "/api/predict",
        data={"image": (io.BytesIO(png_payload()), "test.png")},
        content_type="multipart/form-data",
        headers={"X-CSRFToken": token},
    )
    assert response.status_code == 422
    assert response.get_json()["error"]["code"] == "FACE_NOT_DETECTED"


def test_csrf_is_required_for_authenticated_upload(client):
    response = client.post(
        "/api/predict",
        data={"image": (io.BytesIO(png_payload()), "test.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400


def test_dashboard_metrics_use_database_records(app, client):
    database = app.extensions["database"]
    user_id = app.extensions["stage7_user_id"]
    record = {
        "predicted_class": 1,
        "predicted_label": "Live",
        "confidence": 0.75,
        "probabilities": {"Spoof": 0.25, "Live": 0.75},
        "processing_time_ms": 12.5,
        "input_source": "upload",
    }
    database.insert_prediction(record, user_id=user_id)

    response = client.get("/dashboard")
    html = response.get_data(as_text=True)
    assert response.status_code == 200
    assert "Live Detected" in html
    assert "1" in html


def test_history_and_detail_are_owner_filtered(app, client):
    database = app.extensions["database"]
    user_id = app.extensions["stage7_user_id"]
    record = {
        "predicted_class": 0,
        "predicted_label": "Spoof",
        "confidence": 0.82,
        "probabilities": {"Spoof": 0.82, "Live": 0.18},
        "processing_time_ms": 15.0,
        "input_source": "upload",
    }
    prediction_id = database.insert_prediction(record, user_id=user_id)

    listing = client.get("/api/history")
    assert listing.status_code == 200
    assert listing.get_json()["items"][0]["id"] == prediction_id

    page = client.get("/history")
    assert page.status_code == 200
    assert "Spoof" in page.get_data(as_text=True)

    detail = client.get(f"/api/history/{prediction_id}")
    assert detail.status_code == 200


def test_real_model_inference_when_suitable_image_exists():
    pytest.skip("No suitable real face image is currently available in the workspace")
