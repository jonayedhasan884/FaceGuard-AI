import os
import re
import io
from PIL import Image

import pytest

from app import create_app


class Stage8TestingConfig:
    BASE_DIR = __import__("pathlib").Path(__file__).resolve().parents[1]
    APP_DIR = BASE_DIR / "app"
    MODEL_CHECKPOINT_PATH = BASE_DIR / "models" / "best_efficientnet_b0.pth"
    DATABASE_PATH = BASE_DIR / "tmp" / "stage8.db"
    TEMP_UPLOAD_DIR = BASE_DIR / "tmp" / "stage8_uploads"
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024
    ALLOWED_IMAGE_EXTENSIONS = frozenset({"jpg", "jpeg", "png", "webp"})
    ALLOWED_IMAGE_MIME_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})
    UPLOAD_RETENTION_MINUTES = 60
    SECRET_KEY = "stage8-test-secret"
    TESTING = True
    DEBUG = False
    WTF_CSRF_ENABLED = True


@pytest.fixture
def app(tmp_path):
    Stage8TestingConfig.DATABASE_PATH = tmp_path / "stage8.db"
    Stage8TestingConfig.TEMP_UPLOAD_DIR = tmp_path / "uploads"
    return create_app(Stage8TestingConfig)


def test_two_authenticated_users_have_isolated_empty_history(app):
    database = app.extensions["database"]
    alpha_id = database.create_user("Stage8 Alpha", "alpha@example.test", "unused-test-hash")
    beta_id = database.create_user("Stage8 Beta", "beta@example.test", "unused-test-hash")

    alpha_client = app.test_client()
    beta_client = app.test_client()

    with alpha_client.session_transaction() as session:
        session["user_id"] = alpha_id
    with beta_client.session_transaction() as session:
        session["user_id"] = beta_id

    alpha_history = alpha_client.get("/api/history")
    beta_history = beta_client.get("/api/history")

    assert alpha_history.status_code == 200
    assert beta_history.status_code == 200
    assert alpha_history.get_json()["items"] == []
    assert beta_history.get_json()["items"] == []


def test_model_unavailable_is_reported_without_prediction(app):
    app.extensions["pad_model"] = None
    app.extensions["model_error"] = "Real checkpoint unavailable"

    client = app.test_client()
    with client.session_transaction() as session:
        session["user_id"] = 1

    login = client.get("/dashboard")
    match = re.search(r'name="csrf_token" value="([^"]+)"', login.get_data(as_text=True))
    assert match is not None
    stream = io.BytesIO()
    Image.new("RGB", (224, 224), (128, 128, 128)).save(stream, format="PNG")
    response = client.post(
        "/api/predict",
        data={"image": (io.BytesIO(stream.getvalue()), "test.png")},
        content_type="multipart/form-data",
        headers={"X-CSRFToken": match.group(1)},
    )
    assert response.status_code == 503
    assert response.get_json()["error"]["code"] == "MODEL_NOT_READY"


def test_real_image_inference_when_explicit_environment_image_is_available():
    image_path = os.environ.get("FACEGUARD_REAL_TEST_IMAGE")
    if not image_path:
        pytest.skip("No FACEGUARD_REAL_TEST_IMAGE environment image was provided")

    from pathlib import Path

    if not Path(image_path).is_file():
        pytest.skip("Configured FACEGUARD_REAL_TEST_IMAGE does not exist")

    import cv2
    import numpy as np
    from PIL import Image

    from app.services.model_service import EfficientNetPadModel

    model = EfficientNetPadModel(Path("models/best_efficientnet_b0.pth"))

    with Image.open(image_path) as image:
        image = image.convert("RGB")
        gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        faces = cascade.detectMultiScale(
            cv2.equalizeHist(gray),
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(48, 48),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )

        if len(faces) != 1:
            pytest.skip("Configured image is not a verified single-face demonstration image")

        x, y, width, height = (int(value) for value in faces[0])
        crop = image.crop((x, y, x + width, y + height))
        result = model.predict(crop)

    assert result["predicted_class"] in (0, 1)
    assert result["predicted_label"] in ("Live", "Spoof")
    assert 0.0 <= result["confidence"] <= 1.0
