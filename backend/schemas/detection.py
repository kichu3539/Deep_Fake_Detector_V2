from datetime import datetime
from typing import Any
from pydantic import BaseModel


class AnalysisResultResponse(BaseModel):
    id: str
    media_type: str
    status: str
    original_filename: str
    mime_type: str
    file_size_bytes: int
    file_sha256: str
    classification: str | None = None
    ai_score: float | None = None
    human_score: float | None = None
    manipulation_score: float | None = None
    model_confidence: float | None = None
    risk_level: str | None = None
    primary_model_name: str | None = None
    primary_model_version: str | None = None
    evidence: list[str] = []
    explanation: str | None = None
    metadata: dict[str, Any] = {}
    visualizations: dict[str, Any] = {}
    model_outputs: list[dict[str, Any]] = []
    chain_of_custody: dict[str, Any] = {}
    error_message: str | None = None
    processing_ms: float | None = None
    created_at: datetime
    completed_at: datetime | None = None


class VideoJobAcceptedResponse(BaseModel):
    analysis_id: str
    status: str
    message: str
    poll_url: str
    frames_url: str