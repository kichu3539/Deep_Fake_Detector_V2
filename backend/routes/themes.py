from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from backend.database import get_db
from backend.models.theme import ThemeSetting

router = APIRouter(prefix="/api/theme", tags=["Theme"])


@router.get("/active")
def get_active_theme(db: Session = Depends(get_db)):
    theme = db.query(ThemeSetting).filter(ThemeSetting.is_published.is_(True)).order_by(ThemeSetting.id.desc()).first()
    if not theme:
        theme = ThemeSetting()
        db.add(theme)
        db.commit()
        db.refresh(theme)

    return {
        "name": theme.name,
        "mode": theme.mode,
        "app_name": theme.app_name,
        "logo_url": theme.logo_url,
        "favicon_url": theme.favicon_url,
        "maintenance_mode": theme.maintenance_mode,
        "css_variables": {
            "--primary-color": theme.primary_color,
            "--secondary-color": theme.secondary_color,
            "--background-color": theme.background_color,
            "--sidebar-color": theme.sidebar_color,
            "--button-color": theme.button_color,
            "--text-color": theme.text_color,
            "--font-family": theme.font_family,
            "--font-size": theme.font_size,
            "--border-radius": theme.border_radius,
        },
    }