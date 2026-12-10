import enum
import uuid
from datetime import datetime, timezone
from sqlalchemy import Boolean, Column, DateTime, Enum, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship
from backend.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class MediaType(str, enum.Enum):
    IMAGE = "image"
    VIDEO = "video"


class DetectionClass(str, enum.Enum):
    AI_GENERATED = "ai_generated"
    HUMAN_ORIGIN = "human_origin"
    AI_EDITED = "ai_edited"
    FACE_SWAPPED = "face_swapped"
    SUSPICIOUS = "suspicious"
    INCONCLUSIVE = "inconclusive"


class AnalysisStatus(str, enum.Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class Analysis(Base):
    __tablename__ = "analyses"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id = Column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    media_type = Column(Enum(MediaType), nullable=False, index=True)
    status = Column(Enum(AnalysisStatus), default=AnalysisStatus.QUEUED, nullable=False, index=True)

    original_filename = Column(String(255), nullable=False)
    mime_type = Column(String(100), nullable=False)
    file_size_bytes = Column(Integer, nullable=False)
    stored_path = Column(String(512), nullable=False)
    file_sha256 = Column(String(64), nullable=False, index=True)

    # Classification and non-calibrated scores (distinct from confidence)
    classification = Column(Enum(DetectionClass), nullable=True, index=True)
    ai_score = Column(Float, nullable=True)
    human_score = Column(Float, nullable=True)
    manipulation_score = Column(Float, nullable=True)
    model_confidence = Column(Float, nullable=True)
    risk_level = Column(String(20), nullable=True)  # "Low" | "Medium" | "High" | "Indeterminate"
    primary_model_name = Column(String(120), nullable=True)
    primary_model_version = Column(String(40), nullable=True)

    # Structured forensic outputs (JSON text)
    evidence_json = Column(Text, nullable=True)
    explanation_text = Column(Text, nullable=True)
    metadata_json = Column(Text, nullable=True)
    visualizations_json = Column(Text, nullable=True)
    model_outputs_json = Column(Text, nullable=True)
    chain_of_custody_json = Column(Text, nullable=True)
    error_message = Column(Text, nullable=True)

    # Report artifact
    report_path = Column(String(512), nullable=True)
    report_sha256 = Column(String(64), nullable=True)
    processing_ms = Column(Float, nullable=True)
    is_saved = Column(Boolean, default=False, nullable=False)

    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)
    completed_at = Column(DateTime(timezone=True), nullable=True)

    user = relationship("User", back_populates="analyses")