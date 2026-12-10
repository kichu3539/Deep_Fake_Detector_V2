from datetime import datetime
from typing import Any
from pydantic import BaseModel, Field


class ExternalModelCreateRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    version: str = Field(..., min_length=1, max_length=40)
    supported_media_types: str = Field(default="image", max_length=50)
    api_endpoint: str = Field(..., min_length=8, max_length=512)
    api_auth_method: str = Field(default="bearer")  # "bearer" | "header" | "none"
    api_key: str | None = Field(default=None, max_length=512)
    request_format: dict[str, Any] = Field(default_factory=dict)
    response_mapping: dict[str, Any] = Field(default_factory=dict)
    timeout_seconds: int = Field(default=30, ge=2, le=180)
    retry_count: int = Field(default=2, ge=0, le=5)
    threshold: float = Field(default=0.5, ge=0.05, le=0.99)
    priority: int = Field(default=100, ge=1, le=1000)
    is_calibrated: bool = False
    description: str | None = None
    documentation: str | None = None
    limitations: str | None = None
    dataset_info: str | None = None


class ModelUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=2, max_length=120)
    version: str | None = Field(default=None, min_length=1, max_length=40)
    supported_media_types: str | None = None
    input_width: int | None = Field(default=None, ge=16, le=2048)
    input_height: int | None = Field(default=None, ge=16, le=2048)
    preprocessing_config: dict[str, Any] | None = None
    threshold: float | None = Field(default=None, ge=0.05, le=0.99)
    priority: int | None = Field(default=None, ge=1, le=1000)
    supports_gradcam: bool | None = None
    is_calibrated: bool | None = None
    api_endpoint: str | None = None
    api_auth_method: str | None = None
    api_key: str | None = None
    request_format: dict[str, Any] | None = None
    response_mapping: dict[str, Any] | None = None
    timeout_seconds: int | None = Field(default=None, ge=2, le=180)
    retry_count: int | None = Field(default=None, ge=0, le=5)
    description: str | None = None
    documentation: str | None = None
    limitations: str | None = None
    dataset_info: str | None = None
    metrics: dict[str, Any] | None = None


class ModelResponse(BaseModel):
    id: str
    name: str
    version: str
    model_format: str
    supported_media_types: str
    file_sha256: str | None = None
    input_width: int
    input_height: int
    preprocessing_config: dict[str, Any] = {}
    threshold: float
    priority: int
    is_enabled: bool
    is_active: bool
    supports_gradcam: bool
    is_calibrated: bool
    api_endpoint: str | None = None
    api_auth_method: str | None = None
    has_api_key: bool = False
    timeout_seconds: int
    retry_count: int
    description: str | None = None
    documentation: str | None = None
    limitations: str | None = None
    dataset_info: str | None = None
    metrics: dict[str, Any] = {}
    avg_latency_ms: float | None = None
    created_at: datetime
    updated_at: datetime


class UserStatusUpdateRequest(BaseModel):
    status: str | None = None  # "active" | "inactive" | "suspended"
    api_access_enabled: bool | None = None
    is_verified: bool | None = None