import io
import os
from cryptography.fernet import Fernet

os.environ["DATABASE_URL"] = "sqlite:///./storage/test_phase8_10.db"
os.environ["JWT_SECRET_KEY"] = "test-secret-key-at-least-32-characters-long-phase810"
os.environ["ENCRYPTION_KEY"] = Fernet.generate_key().decode()
os.environ["ENVIRONMENT"] = "development"

import numpy as np
from PIL import Image
import pytest
from fastapi.testclient import TestClient

from backend.database import Base, SessionLocal, engine
from backend.main import app
from backend.models.user import AccountStatus, User, UserRole
from backend.security.authentication import hash_password


def _sample_jpeg() -> bytes:
    arr = np.full((64, 64, 3), 140, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


@pytest.fixture(autouse=True)
def clean_db():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def _login(client: TestClient, email: str, password: str, role: UserRole) -> str:
    db = SessionLocal()
    db.add(
        User(
            email=email,
            full_name="Test Account",
            password_hash=hash_password(password),
            role=role,
            status=AccountStatus.ACTIVE,
            is_verified=True,
        )
    )
    db.commit()
    db.close()
    url = "/api/auth/admin/login" if role == UserRole.ADMIN else "/api/auth/login"
    return client.post(url, json={"email": email, "password": password}).json()["access_token"]


def test_user_history_pdf_report_and_deletion(client):
    token = _login(client, "user8@verilens.com", "UserForensics!2026", UserRole.USER)
    headers = {"Authorization": f"Bearer {token}"}

    upload = client.post(
        "/api/detect/image",
        headers=headers,
        files={"file": ("evidence.jpg", _sample_jpeg(), "image/jpeg")},
    )
    assert upload.status_code == 201
    analysis_id = upload.json()["id"]

    # History lists the analysis
    hist = client.get("/api/history", headers=headers)
    assert hist.status_code == 200
    assert len(hist.json()) == 1

    # PDF report streams valid PDF bytes
    pdf = client.get(f"/api/history/{analysis_id}/report", headers=headers)
    assert pdf.status_code == 200
    assert pdf.headers["content-type"] == "application/pdf"
    assert pdf.content.startswith(b"%PDF")

    # User can delete their own analysis
    assert client.delete(f"/api/history/{analysis_id}", headers=headers).status_code == 204
    assert client.get("/api/history", headers=headers).json() == []


def test_admin_analytics_and_audit_logs(client):
    adm = _login(client, "admin9@verilens.com", "AdminForensics!2026", UserRole.ADMIN)
    headers = {"Authorization": f"Bearer {adm}"}

    stats = client.get("/api/admin/analytics", headers=headers)
    assert stats.status_code == 200
    assert stats.json()["total_users"] >= 1

    logs = client.get("/api/admin/logs", headers=headers)
    assert logs.status_code == 200
    assert isinstance(logs.json(), list)