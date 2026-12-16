import re

import pytest

from app import create_app


class AuthTestingConfig:
    BASE_DIR = __import__("pathlib").Path(__file__).resolve().parents[1]
    APP_DIR = BASE_DIR / "app"
    MODEL_CHECKPOINT_PATH = BASE_DIR / "models" / "best_efficientnet_b0.pth"
    DATABASE_PATH = BASE_DIR / "tmp" / "auth_test.db"
    TEMP_UPLOAD_DIR = BASE_DIR / "tmp" / "auth_test_uploads"
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024
    ALLOWED_IMAGE_EXTENSIONS = frozenset({"jpg", "jpeg", "png", "webp"})
    ALLOWED_IMAGE_MIME_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})
    UPLOAD_RETENTION_MINUTES = 60
    SECRET_KEY = "auth-test-secret"
    TESTING = True
    DEBUG = False
    WTF_CSRF_ENABLED = True
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = False


@pytest.fixture
def app(tmp_path):
    AuthTestingConfig.DATABASE_PATH = tmp_path / "auth.db"
    AuthTestingConfig.TEMP_UPLOAD_DIR = tmp_path / "uploads"
    return create_app(AuthTestingConfig)


@pytest.fixture
def client(app):
    return app.test_client()


def csrf_token(client, url):
    response = client.get(url)
    match = re.search(r'name="csrf_token" value="([^"]+)"', response.get_data(as_text=True))
    assert match is not None
    return match.group(1)


def test_login_and_register_pages_render(client):
    assert client.get("/login").status_code == 200
    assert client.get("/register").status_code == 200


def test_protected_page_redirects_to_login(client):
    response = client.get("/dashboard")
    assert response.status_code == 302
    assert "/login" in response.location


def test_registration_requires_csrf(client):
    response = client.post("/register", data={
        "full_name": "Test User",
        "email": "test@example.com",
        "password": "strong-password",
        "confirm_password": "strong-password",
    })
    assert response.status_code == 400


def test_registration_validation(client):
    token = csrf_token(client, "/register")
    response = client.post("/register", data={
        "csrf_token": token,
        "full_name": "T",
        "email": "invalid-email",
        "password": "short",
        "confirm_password": "different",
    })
    assert response.status_code == 400


def test_registration_login_logout_flow(client):
    register_token = csrf_token(client, "/register")
    registration = client.post("/register", data={
        "csrf_token": register_token,
        "full_name": "Test User",
        "email": "test@example.com",
        "password": "strong-password",
        "confirm_password": "strong-password",
    })
    assert registration.status_code == 302
    assert registration.location.endswith("/login")

    login_token = csrf_token(client, "/login")
    login = client.post("/login", data={
        "csrf_token": login_token,
        "email": "test@example.com",
        "password": "strong-password",
    })
    assert login.status_code == 302
    assert login.location.endswith("/dashboard")

    dashboard = client.get("/dashboard")
    assert dashboard.status_code == 200

    logout_token = csrf_token(client, "/dashboard")
    logout = client.post("/logout", data={"csrf_token": logout_token})
    assert logout.status_code == 302


def test_api_post_requires_csrf_for_authenticated_session(client):
    with client.session_transaction() as session:
        session["user_id"] = 1

    response = client.post("/api/predict", data={})
    assert response.status_code == 400


def test_api_post_requires_authentication_after_csrf(client):
    token = csrf_token(client, "/login")
    response = client.post("/api/predict", data={"csrf_token": token})
    assert response.status_code == 401


def test_prediction_history_isolated_by_authenticated_user(app, client):
    database = app.extensions["database"]
    user1_id = database.create_user(
        "First User",
        "first@example.com",
        "unused-test-hash",
    )
    user2_id = database.create_user(
        "Second User",
        "second@example.com",
        "unused-test-hash",
    )

    record = {
        "predicted_class": 1,
        "predicted_label": "Live",
        "confidence": 0.75,
        "probabilities": {"Spoof": 0.25, "Live": 0.75},
        "processing_time_ms": 12.5,
        "input_source": "upload",
    }
    first_prediction = database.insert_prediction(record, user_id=user1_id)
    second_prediction = database.insert_prediction(record, user_id=user2_id)

    assert database.get_prediction(first_prediction, user_id=user1_id) is not None
    assert database.get_prediction(first_prediction, user_id=user2_id) is None
    assert database.get_prediction(second_prediction, user_id=user1_id) is None

    with client.session_transaction() as session:
        session["user_id"] = user1_id

    listing = client.get("/api/history")
    assert listing.status_code == 200
    assert [item["id"] for item in listing.get_json()["items"]] == [first_prediction]

    forbidden_detail = client.get(f"/api/history/{second_prediction}")
    assert forbidden_detail.status_code == 404


def test_login_cookie_is_httponly_and_samesite_lax(app, client):
    database = app.extensions["database"]
    from werkzeug.security import generate_password_hash

    database.create_user("Cookie User", "cookie@example.com", generate_password_hash("cookie-password"))
    token = csrf_token(client, "/login")

    response = client.post("/login", data={
        "csrf_token": token,
        "email": "cookie@example.com",
        "password": "cookie-password",
    })

    set_cookie = response.headers.get("Set-Cookie", "")
    assert "HttpOnly" in set_cookie
    assert "SameSite=Lax" in set_cookie


def test_production_config_requires_secret_and_secure_cookies(monkeypatch):
    from config import ProductionConfig

    monkeypatch.setattr(ProductionConfig, "SECRET_KEY", None)
    with pytest.raises(RuntimeError, match="Production SECRET_KEY"):
        create_app(ProductionConfig)

    monkeypatch.setattr(ProductionConfig, "SECRET_KEY", "test-production-secret")
    assert ProductionConfig.SESSION_COOKIE_SECURE is True
    assert ProductionConfig.WTF_CSRF_SSL_STRICT is True


def test_invalid_login_does_not_create_session(client):
    token = csrf_token(client, "/login")
    response = client.post("/login", data={
        "csrf_token": token,
        "email": "missing@example.com",
        "password": "incorrect-password",
    })
    assert response.status_code == 401

    with client.session_transaction() as session:
        assert "user_id" not in session
