import os
from cryptography.fernet import Fernet

# Configure isolated test environment before importing app modules
os.environ["DATABASE_URL"] = "sqlite:///./storage/test_verilens.db"
os.environ["JWT_SECRET_KEY"] = "test-secret-key-at-least-32-characters-long-12345"
os.environ["ENCRYPTION_KEY"] = Fernet.generate_key().decode()
os.environ["ENVIRONMENT"] = "development"

import pytest
from fastapi.testclient import TestClient
from backend.database import Base, SessionLocal, engine
from backend.main import app
from backend.models.user import AccountStatus, User, UserRole
from backend.security.authentication import hash_password
from backend.security.encryption import decrypt_secret, encrypt_secret


@pytest.fixture(autouse=True)
def reset_db():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_user_registration_verification_and_login(client):
    reg = client.post(
        "/api/auth/register",
        json={"email": "analyst@example.com", "full_name": "Test Analyst", "password": "StrongPassword!123"},
    )
    assert reg.status_code == 201
    token = reg.json()["dev_verification_token"]

    verify = client.post("/api/auth/verify-email", json={"token": token})
    assert verify.status_code == 200

    login = client.post(
        "/api/auth/login",
        json={"email": "analyst@example.com", "password": "StrongPassword!123"},
    )
    assert login.status_code == 200
    access_token = login.json()["access_token"]

    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {access_token}"})
    assert me.status_code == 200
    assert me.json()["is_verified"] is True

    # Regular user token MUST be rejected on admin endpoints
    admin_check = client.get("/api/auth/admin/me", headers={"Authorization": f"Bearer {access_token}"})
    assert admin_check.status_code == 403


def test_admin_portal_isolation_and_logout_revocation(client):
    db = SessionLocal()
    db.add(
        User(
            email="rootadmin@example.com",
            full_name="Security Admin",
            password_hash=hash_password("AdminUltraSecret!2026"),
            role=UserRole.ADMIN,
            status=AccountStatus.ACTIVE,
            is_verified=True,
        )
    )
    db.commit()
    db.close()

    res = client.post(
        "/api/auth/admin/login",
        json={"email": "rootadmin@example.com", "password": "AdminUltraSecret!2026"},
    )
    assert res.status_code == 200
    admin_token = res.json()["access_token"]

    assert client.get("/api/auth/admin/me", headers={"Authorization": f"Bearer {admin_token}"}).status_code == 200

    # Logout must revoke the token JTI
    client.post("/api/auth/logout", headers={"Authorization": f"Bearer {admin_token}"})
    assert client.get("/api/auth/admin/me", headers={"Authorization": f"Bearer {admin_token}"}).status_code == 401


def test_secret_encryption_and_theme_contract(client):
    cipher = encrypt_secret("sk-external-detector-secret")
    assert cipher != "sk-external-detector-secret"
    assert decrypt_secret(cipher) == "sk-external-detector-secret"

    theme_res = client.get("/api/theme/active")
    assert theme_res.status_code == 200
    assert "--primary-color" in theme_res.json()["css_variables"]