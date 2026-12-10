import io
import os
from pathlib import Path
from cryptography.fernet import Fernet

os.environ["DATABASE_URL"] = "sqlite:///./storage/test_phase6_7.db"
os.environ["JWT_SECRET_KEY"] = "test-secret-key-at-least-32-characters-long-phase67"
os.environ["ENCRYPTION_KEY"] = Fernet.generate_key().decode()
os.environ["ENVIRONMENT"] = "development"

import numpy as np
import onnx
from onnx import TensorProto, helper
from PIL import Image
import pytest
from fastapi.testclient import TestClient

from backend.database import Base, SessionLocal, engine
from backend.main import app
from backend.models.detection_model import DetectionModel
from backend.models.user import AccountStatus, User, UserRole
from backend.security.authentication import hash_password
from backend.services.model_registry import model_registry


def _valid_onnx_bytes(logits: list[float]) -> bytes:
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 32, 32])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, len(logits)])
    c = helper.make_tensor("const_logits", TensorProto.FLOAT, [1, len(logits)], logits)
    z = helper.make_tensor("zero_val", TensorProto.FLOAT, [1], [0.0])
    n1 = helper.make_node("ReduceMean", ["input"], ["mean_val"], keepdims=0)
    n2 = helper.make_node("Mul", ["mean_val", "zero_val"], ["zeroed"])
    n3 = helper.make_node("Add", ["zeroed", "const_logits"], ["output"])
    graph = helper.make_graph([n1, n2, n3], "phase6_model", [x], [y], initializer=[c, z])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    return model.SerializeToString()


def _sample_jpeg() -> bytes:
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[16:48, 16:48] = [210, 90, 90]
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


@pytest.fixture(autouse=True)
def clean_db():
    model_registry.clear_cache()
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield
    model_registry.clear_cache()
    Base.metadata.drop_all(bind=engine)


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def _admin_token(client: TestClient) -> str:
    db = SessionLocal()
    db.add(
        User(
            email="admin@verilens.com",
            full_name="Lead Admin",
            password_hash=hash_password("AdminForensics!2026"),
            role=UserRole.ADMIN,
            status=AccountStatus.ACTIVE,
            is_verified=True,
        )
    )
    db.commit()
    db.close()
    res = client.post("/api/auth/admin/login", json={"email": "admin@verilens.com", "password": "AdminForensics!2026"})
    return res.json()["access_token"]


def _user_token(client: TestClient) -> str:
    db = SessionLocal()
    db.add(
        User(
            email="analyst@verilens.com",
            full_name="Analyst One",
            password_hash=hash_password("AnalystForensics!2026"),
            role=UserRole.USER,
            status=AccountStatus.ACTIVE,
            is_verified=True,
        )
    )
    db.commit()
    db.close()
    res = client.post("/api/auth/login", json={"email": "analyst@verilens.com", "password": "AnalystForensics!2026"})
    return res.json()["access_token"]


def test_model_upload_validation_activation_test_and_rollback(client):
    adm = _admin_token(client)
    headers = {"Authorization": f"Bearer {adm}"}

    # 1. Corrupt ONNX bytes must be rejected
    bad = client.post(
        "/api/admin/models/upload",
        headers=headers,
        data={"name": "BrokenModel", "version": "1.0.0"},
        files={"file": ("broken.onnx", b"not-a-valid-protobuf", "application/octet-stream")},
    )
    assert bad.status_code == 400

    # 2. Upload v1.0.0 and v2.0.0 of a valid ONNX detector
    up1 = client.post(
        "/api/admin/models/upload",
        headers=headers,
        data={
            "name": "ForensicNet",
            "version": "1.0.0",
            "input_width": "32",
            "input_height": "32",
            "supports_gradcam": "true",
        },
        files={"file": ("v1.onnx", _valid_onnx_bytes([-2.0, 2.5]), "application/octet-stream")},
    )
    assert up1.status_code == 201
    m1_id = up1.json()["id"]

    up2 = client.post(
        "/api/admin/models/upload",
        headers=headers,
        data={"name": "ForensicNet", "version": "2.0.0", "input_width": "32", "input_height": "32"},
        files={"file": ("v2.onnx", _valid_onnx_bytes([-3.0, 3.0]), "application/octet-stream")},
    )
    assert up2.status_code == 201
    m2_id = up2.json()["id"]

    # 3. Activate v2.0.0, test it, then rollback to v1.0.0
    assert client.post(f"/api/admin/models/{m2_id}/activate", headers=headers).status_code == 200
    test_res = client.post(f"/api/admin/models/{m2_id}/test", headers=headers)
    assert test_res.status_code == 200
    assert test_res.json()["status"] == "passed"

    rb = client.post(f"/api/admin/models/{m1_id}/rollback", headers=headers)
    assert rb.status_code == 200
    assert rb.json()["is_active"] is True

    models = client.get("/api/admin/models", headers=headers).json()
    v2_state = next(m for m in models if m["id"] == m2_id)
    assert v2_state["is_active"] is False


def test_external_api_secret_is_never_leaked_and_user_governance_works(client):
    adm = _admin_token(client)
    usr = _user_token(client)
    headers = {"Authorization": f"Bearer {adm}"}

    ext = client.post(
        "/api/admin/models/external",
        headers=headers,
        json={
            "name": "ExternalSentinel",
            "version": "1.2",
            "api_endpoint": "https://detector.example.com/analyze",
            "api_auth_method": "bearer",
            "api_key": "super-secret-api-token-999",
        },
    )
    assert ext.status_code == 201
    body = ext.json()
    assert body["has_api_key"] is True
    assert "super-secret-api-token-999" not in str(body)

    # Admin user list & suspension
    users = client.get("/api/admin/users", headers=headers).json()
    target = next(u for u in users if u["email"] == "analyst@verilens.com")
    susp = client.patch(f"/api/admin/users/{target['id']}", headers=headers, json={"status": "suspended"})
    assert susp.status_code == 200

    # Suspended user is blocked from accessing protected endpoints
    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {usr}"})
    assert me.status_code == 403