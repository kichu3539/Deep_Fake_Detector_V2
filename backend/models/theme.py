from datetime import datetime, timezone
from sqlalchemy import Boolean, Column, DateTime, Integer, String
from backend.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ThemeSetting(Base):
    __tablename__ = "theme_settings"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(80), default="Forensic Dark Navy", nullable=False)
    mode = Column(String(16), default="dark", nullable=False)  # "light" | "dark" | "system"
    primary_color = Column(String(20), default="#635bff", nullable=False)
    secondary_color = Column(String(20), default="#161b2e", nullable=False)
    background_color = Column(String(20), default="#0b0f1e", nullable=False)
    sidebar_color = Column(String(20), default="#111629", nullable=False)
    button_color = Column(String(20), default="#635bff", nullable=False)
    text_color = Column(String(20), default="#e6eaf5", nullable=False)
    font_family = Column(String(120), default="'Inter', system-ui, sans-serif", nullable=False)
    font_size = Column(String(16), default="15px", nullable=False)
    border_radius = Column(String(16), default="12px", nullable=False)
    app_name = Column(String(80), default="VeriLens Forensics", nullable=False)
    logo_url = Column(String(255), default="/static/assets/images/logo.svg", nullable=False)
    favicon_url = Column(String(255), default="/static/assets/icons/favicon.svg", nullable=False)
    maintenance_mode = Column(Boolean, default=False, nullable=False)
    is_published = Column(Boolean, default=True, nullable=False, index=True)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)