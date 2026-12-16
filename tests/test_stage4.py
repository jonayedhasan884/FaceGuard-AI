import io

import pytest
from PIL import Image

from app import create_app
from app.database.database_service import DatabaseService
from app.services.face_detection_service import (
    HaarFaceDetector,
    MultipleFacesDetectedError,
    NoFaceDetectedError,
)


class Stage4TestingConfig:
    BASE_DIR = __import__("pathlib").Path(__file__).resolve().parents[1]
    APP_DIR = BASE_DIR / "app"
    MODEL_CHECKPOINT_PATH = BASE_DIR / "models" / "best_efficientnet_b0.pth"
    DATABASE_PATH = BASE_DIR / "tmp" / "test_faceguard.db"
    TEMP_UPLOAD_DIR = BASE_DIR / "tmp" / "test_uploads"
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024
    ALLOWED_IMAGE_EXTENSIONS = frozenset({"jpg", "jpeg", "png", "webp"})
    ALLOWED_IMAGE_MIME_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})
    WTF_CSRF_ENABLED = False
    UPLOAD_RETENTION_MINUTES = 60
    SECRET_KEY = "test-only-secret"
    TESTING = True
    DEBUG = False


@pytest.fixture
def app(tmp_path):
    Stage4TestingConfig.DATABASE_PATH = tmp_path / "test.db"
    Stage4TestingConfig.TEMP_UPLOAD_DIR = tmp_path / "uploads"
    application = create_app(Stage4TestingConfig)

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
    return application


@pytest.fixture
def client(app):
    client = app.test_client()
    with client.session_transaction() as session:
        session["user_id"] = 1
        session["user_name"] = "Test User"
    return client


def png_payload():
    stream = io.BytesIO()
    Image.new("RGB", (100, 100), (128, 128, 128)).save(stream, format="PNG")
    return stream.getvalue()


def test_database_create_insert_list_and_detail(tmp_path):
    database = DatabaseService(tmp_path / "history.db")
    database.initialize()
    prediction_id = database.insert_prediction(
        {
            "predicted_class": 1,
            "predicted_label": "Live",
            "confidence": 0.75,
            "probabilities": {"Spoof": 0.25, "Live": 0.75},
            "processing_time_ms": 12.5,
            "input_source": "upload",
        }
    )

    assert database.get_prediction(prediction_id)["predicted_label"] == "Live"
    listing = database.list_predictions(page=1, per_page=20)
    assert listing["total"] == 1
    assert listing["items"][0]["id"] == prediction_id


def test_health_endpoint(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.get_json()["status"] == "ready"


def test_valid_upload_predicts_and_stores_record(client):
    response = client.post(
        "/api/predict",
        data={"image": (io.BytesIO(png_payload()), "test.png")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["predicted_class"] in (0, 1)
    assert payload["predicted_label"] in ("Spoof", "Live")

    detail = client.get(f"/api/history/{payload['prediction_id']}")
    assert detail.status_code == 200


def test_missing_upload_is_rejected(client):
    response = client.post("/api/predict")
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "MISSING_IMAGE"


def test_invalid_extension_is_rejected(client):
    response = client.post(
        "/api/predict",
        data={"image": (io.BytesIO(png_payload()), "test.txt")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "INVALID_UPLOAD"


def test_corrupted_png_is_rejected(client):
    response = client.post(
        "/api/predict",
        data={"image": (io.BytesIO(b"not an image"), "test.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400


def test_real_haar_detector_rejects_blank_image():
    detector = HaarFaceDetector()
    blank = Image.new("RGB", (320, 240), (128, 128, 128))

    with pytest.raises(NoFaceDetectedError):
        detector.detect_and_crop(blank)


def test_no_face_is_rejected(app):
    class NoFaceDetector:
        def detect_and_crop(self, image):
            raise NoFaceDetectedError("No face was detected in the image.")

    app.extensions["face_detector"] = NoFaceDetector()
    test_client = app.test_client()
    with test_client.session_transaction() as session:
        session["user_id"] = 1
    response = test_client.post(
        "/api/predict",
        data={"image": (io.BytesIO(png_payload()), "test.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 422
    assert response.get_json()["error"]["code"] == "FACE_NOT_DETECTED"


def test_multiple_faces_are_rejected(app):
    class MultipleFaceDetector:
        def detect_and_crop(self, image):
            raise MultipleFacesDetectedError("Multiple faces were detected.")

    app.extensions["face_detector"] = MultipleFaceDetector()
    test_client = app.test_client()
    with test_client.session_transaction() as session:
        session["user_id"] = 1
    response = test_client.post(
        "/api/predict",
        data={"image": (io.BytesIO(png_payload()), "test.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 422
    assert response.get_json()["error"]["code"] == "MULTIPLE_FACES"


def test_history_pagination_and_invalid_params(client):
    listing = client.get("/api/history?page=1&per_page=10")
    assert listing.status_code == 200

    invalid = client.get("/api/history?page=abc")
    assert invalid.status_code == 400


def test_history_detail_not_found(client):
    response = client.get("/api/history/999999")
    assert response.status_code == 404
