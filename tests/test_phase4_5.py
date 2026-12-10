import io
import json
import os
from pathlib import Path
from cryptography.fernet import Fernet

os.environ["DATABASE_URL"] = "sqlite:///./storage/test_phase4_5.db"
os.environ["JWT_SECRET_KEY"] = "test-secret-key-at-least-32-characters-long-98765"
os.environ["ENCRYPTION_KEY"] = Fernet.generate_key().decode()
os.environ["ENVIRONMENT"] = "development"

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper
from PIL import Image
import pytest
from fastapi.testclient import TestClient

from backend.database import Base, SessionLocal, engine
from backend.main import app
from backend.models.detection_model import DetectionModel, ModelFormat
from backend.models.user import AccountStatus, User, UserRole
from backend.security.authentication import hash_password
from backend.security.encryption import sha256_hex
from backend.services.model_registry import model_registry


def _build_constant_onnx(path: Path, logits: list[float]) -> str:
    """Creates a real, valid ONNX graph that takes an image tensor and outputs deterministic logits."""
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 32, 32])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, len(logits)])
    const_tensor = helper.make_tensor("const_logits", TensorProto.FLOAT, [1, len(logits)], logits)
    # ReduceMean keeps the input connected to the graph, then multiplies by 0 and adds deterministic logits
    zero_t = helper.make_tensor("zero_val", TensorProto.FLOAT, [1], [0.0])
    n1 = helper.make_node("ReduceMean", ["input"], ["mean_val"], keepdims=0)
    n2 = helper.make_node("Mul", ["mean_val", "zero_val"], ["zeroed"])
    n3 = helper.make_node("Add", ["zeroed", "const_logits"], ["output"])
    graph = helper.make_graph([n1, n2, n3], "test_detector", [x], [y], initializer=[const_tensor, zero_t])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return sha256_hex(path.read_bytes())


def _make_sample_jpeg() -> bytes:
    img = Image.fromarray(np.random.randint(40, 220, (128, 128, 3), dtype=np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _make_sample_avi(tmp_path: Path) -> bytes:
    vid_path = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (128, 128))
    for i in range(15):
        frame = np.full((128, 128, 3), (i * 15) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return vid_path.read_bytes()


@pytest.fixture(autouse=True)
def clean_state():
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


def _create_user_and_token(client: TestClient, email: str) -> str:
    db = SessionLocal()
    db.add(
        User(
            email=email,
            full_name="Forensic Analyst",
            password_hash=hash_password("AnalystPass!2026"),
            role=UserRole.USER,
            status=AccountStatus.ACTIVE,
            is_verified=True,
        )
    )
    db.commit()
    db.close()
    res = client.post("/api/auth/login", json={"email": email, "password": "AnalystPass!2026"})
    return res.json()["access_token"]


def test_executable_disguised_as_jpg_is_blocked(client):
    token = _create_user_and_token(client, "sec@example.com")
    fake_exe = b"MZ\x90\x00\x03\x00\x00\x00This is an executable payload"
    res = client.post(
        "/api/detect/image",
        headers={"Authorization": f"Bearer {token}"},
        files={"file": ("malware.jpg", fake_exe, "image/jpeg")},
    )
    assert res.status_code == 400
    assert "blocked" in res.json()["detail"].lower()


def test_no_configured_model_returns_explicit_inconclusive_notice(client):
    token = _create_user_and_token(client, "nomodel@example.com")
    res = client.post(
        "/api/detect/image",
        headers={"Authorization": f"Bearer {token}"},
        files={"file": ("photo.jpg", _make_sample_jpeg(), "image/jpeg")},
    )
    assert res.status_code == 201
    body = res.json()
    assert body["classification"] == "inconclusive"
    assert body["ai_score"] is None
    assert body["explanation"] == "No compatible detection model is currently configured."
    assert "disclaimer" in body["metadata"]


def test_real_onnx_inference_and_multi_model_disagreement(client, tmp_path):
    token = _create_user_and_token(client, "onnx@example.com")
    model_a_path = tmp_path / "model_ai_high.onnx"
    sha_a = _build_constant_onnx(model_a_path, [-2.5, 3.5])  # High AI score (~0.997)

    db = SessionLocal()
    db.add(
        DetectionModel(
            name="RealONNX-A",
            version="1.0.0",
            model_format=ModelFormat.ONNX,
            supported_media_types="image,video",
            file_path=str(model_a_path),
            file_sha256=sha_a,
            input_width=32,
            input_height=32,
            threshold=0.6,
            priority=1,
            is_enabled=True,
            is_active=True,
        )
    )
    db.commit()
    db.close()

    res = client.post(
        "/api/detect/image",
        headers={"Authorization": f"Bearer {token}"},
        files={"file": ("synthetic.jpg", _make_sample_jpeg(), "image/jpeg")},
    )
    assert res.status_code == 201
    body = res.json()
    assert body["classification"] == "ai_generated"
    assert body["ai_score"] > 0.9
    assert body["primary_model_name"] == "RealONNX-A"

    # Add a second enabled model that strongly disagrees (low AI score ~0.002)
    model_b_path = tmp_path / "model_ai_low.onnx"
    sha_b = _build_constant_onnx(model_b_path, [3.5, -2.5])
    db = SessionLocal()
    db.add(
        DetectionModel(
            name="RealONNX-B",
            version="1.0.0",
            model_format=ModelFormat.ONNX,
            supported_media_types="image",
            file_path=str(model_b_path),
            file_sha256=sha_b,
            input_width=32,
            input_height=32,
            threshold=0.6,
            priority=2,
            is_enabled=True,
        )
    )
    db.commit()
    db.close()

    res2 = client.post(
        "/api/detect/image",
        headers={"Authorization": f"Bearer {token}"},
        files={"file": ("disputed.jpg", _make_sample_jpeg(), "image/jpeg")},
    )
    assert res2.status_code == 201
    assert res2.json()["classification"] == "inconclusive"
    assert res2.json()["risk_level"] == "Indeterminate"


def test_video_pipeline_frames_and_ownership_isolation(client, tmp_path):
    token_owner = _create_user_and_token(client, "owner@example.com")
    token_other = _create_user_and_token(client, "other@example.com")

    model_path = tmp_path / "video_onnx.onnx"
    sha = _build_constant_onnx(model_path, [-2.0, 2.5])
    db = SessionLocal()
    db.add(
        DetectionModel(
            name="VideoONNX",
            version="1.0.0",
            model_format=ModelFormat.ONNX,
            supported_media_types="video",
            file_path=str(model_path),
            file_sha256=sha,
            input_width=32,
            input_height=32,
            threshold=0.6,
            priority=1,
            is_enabled=True,
            is_active=True,
        )
    )
    db.commit()
    db.close()

    upload = client.post(
        "/api/detect/video",
        headers={"Authorization": f"Bearer {token_owner}"},
        files={"file": ("clip.avi", _make_sample_avi(tmp_path), "video/x-msvideo")},
    )
    assert upload.status_code == 202
    analysis_id = upload.json()["analysis_id"]

    # TestClient runs FastAPI BackgroundTasks synchronously before returning
    result = client.get(f"/api/detect/video/{analysis_id}", headers={"Authorization": f"Bearer {token_owner}"})
    assert result.status_code == 200
    assert result.json()["status"] == "completed"
    assert result.json()["classification"] == "ai_generated"

    frames = client.get(f"/api/detect/video/{analysis_id}/frames", headers={"Authorization": f"Bearer {token_owner}"})
    assert frames.status_code == 200
    assert frames.json()["sampling_strategy"]["sampled_frame_count"] > 0
    assert "sampled frames" in frames.json()["sampling_strategy"]["coverage_notice"].lower()

    # Ownership check: another user must NOT access this analysis
    denied = client.get(f"/api/detect/video/{analysis_id}", headers={"Authorization": f"Bearer {token_other}"})
    assert denied.status_code == 404