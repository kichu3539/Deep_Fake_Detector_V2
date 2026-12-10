from pathlib import Path
from functools import lru_cache
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    APP_NAME: str = "VeriLens Forensics"
    ENVIRONMENT: str = "development"
    DEBUG: bool = False

    DATABASE_URL: str = "sqlite:///./storage/verilens_dev.db"

    JWT_SECRET_KEY: str = Field(..., min_length=32)
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60
    ADMIN_TOKEN_EXPIRE_MINUTES: int = 30

    ENCRYPTION_KEY: str = Field(..., min_length=32)

    STORAGE_ROOT: Path = Path("./storage")
    MAX_IMAGE_SIZE_MB: int = 25
    MAX_VIDEO_SIZE_MB: int = 250
    CORS_ORIGINS: str = "http://localhost:8000,http://127.0.0.1:8000"
    COOKIE_SECURE: bool = False

    VIDEO_FRAME_SAMPLE_FPS: float = 1.0
    VIDEO_MAX_SAMPLED_FRAMES: int = 30
    VIDEO_PROCESSING_TIMEOUT_SECONDS: int = 180
    MODEL_DISAGREEMENT_THRESHOLD: float = 0.35

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    @property
    def uploads_dir(self) -> Path:
        return self.STORAGE_ROOT / "uploads"

    @property
    def processed_dir(self) -> Path:
        return self.STORAGE_ROOT / "processed"

    @property
    def reports_dir(self) -> Path:
        return self.STORAGE_ROOT / "reports"

    @property
    def models_dir(self) -> Path:
        return self.STORAGE_ROOT / "models"

    @field_validator("STORAGE_ROOT", mode="after")
    @classmethod
    def ensure_storage_dirs(cls, root: Path) -> Path:
        for sub in ("uploads", "processed", "reports", "models"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        return root


@lru_cache
def get_settings() -> Settings:
    return Settings()