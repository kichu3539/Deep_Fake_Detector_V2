import enum
import uuid
from datetime import datetime, timezone
from sqlalchemy import Boolean, Column, DateTime, Enum, Float, Integer, String, Text
from backend.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ModelFormat(str, enum.Enum):
    H5 = "h5"
    KERAS = "keras"
    PT = "pt"
    PTH = "pth"
    ONNX = "onnx"
    SAVEDMODEL = "savedmodel"
    EXTERNAL_API = "external_api"


class DetectionModel(Base):
    __tablename__ = "detection_models"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String(120), nullable=False, index=True)
    version = Column(String(40), nullable=False)
    model_format = Column(Enum(ModelFormat), nullable=False)
    supported_media_types = Column(String(50), default="image", nullable=False)  # "image", "video", "image,video"

    # Local artifact metadata
    file_path = Column(String(512), nullable=True)
    file_sha256 = Column(String(64), nullable=True)

    # Inference configuration
    input_width = Column(Integer, default=224, nullable=False)
    input_height = Column(Integer, default=224, nullable=False)
    preprocessing_config = Column(Text, nullable=True)  # JSON
    threshold = Column(Float, default=0.5, nullable=False)
    priority = Column(Integer, default=100, nullable=False)
    is_enabled = Column(Boolean, default=False, nullable=False)
    is_active = Column(Boolean, default=False, nullable=False)
    supports_gradcam = Column(Boolean, default=False, nullable=False)
    is_calibrated = Column(Boolean, default=False, nullable=False)

    # External API settings (credentials encrypted at rest)
    api_endpoint = Column(String(512), nullable=True)
    api_auth_method = Column(String(32), nullable=True)  # "bearer" | "header" | "basic"
    encrypted_api_key = Column(Text, nullable=True)
    request_format_json = Column(Text, nullable=True)
    response_mapping_json = Column(Text, nullable=True)
    timeout_seconds = Column(Integer, default=30, nullable=False)
    retry_count = Column(Integer, default=2, nullable=False)

    # Documentation and validation metrics
    description = Column(Text, nullable=True)
    documentation = Column(Text, nullable=True)
    limitations = Column(Text, nullable=True)
    dataset_info = Column(Text, nullable=True)
    metrics_json = Column(Text, nullable=True)
    avg_latency_ms = Column(Float, nullable=True)

    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)