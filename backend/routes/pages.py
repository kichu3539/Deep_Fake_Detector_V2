from pathlib import Path
from fastapi import APIRouter, Request
from fastapi.templating import Jinja2Templates

TEMPLATES_DIR = Path(__file__).resolve().parents[2] / "frontend" / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

router = APIRouter(include_in_schema=False)


@router.get("/")
def landing_page(request: Request):
    return templates.TemplateResponse(request, "index.html", {"page_title": "Home"})


@router.get("/login")
def login_page(request: Request):
    return templates.TemplateResponse(request, "login.html", {"page_title": "User Sign In"})


@router.get("/register")
def register_page(request: Request):
    return templates.TemplateResponse(request, "register.html", {"page_title": "Create Account"})


@router.get("/admin/login")
def admin_login_page(request: Request):
    return templates.TemplateResponse(request, "admin_login.html", {"page_title": "Admin Sign In"})


@router.get("/dashboard")
def user_dashboard_page(request: Request):
    return templates.TemplateResponse(request, "dashboard.html", {"page_title": "Forensic Workspace"})


@router.get("/detect/image")
def image_detection_page(request: Request):
    return templates.TemplateResponse(request, "image_detection.html", {"page_title": "Image Detection"})


@router.get("/detect/video")
def video_detection_page(request: Request):
    return templates.TemplateResponse(request, "video_detection.html", {"page_title": "Video Detection"})


@router.get("/history")
def history_page(request: Request):
    return templates.TemplateResponse(request, "history.html", {"page_title": "Analysis History"})


@router.get("/admin/dashboard")
def admin_dashboard_page(request: Request):
    return templates.TemplateResponse(request, "admin_dashboard.html", {"page_title": "Admin Console"})


@router.get("/admin/users")
def admin_users_page(request: Request):
    return templates.TemplateResponse(request, "admin_users.html", {"page_title": "User Management"})


@router.get("/admin/models")
def admin_models_page(request: Request):
    return templates.TemplateResponse(request, "model_management.html", {"page_title": "AI Model Registry"})


@router.get("/admin/logs")
def admin_logs_page(request: Request):
    return templates.TemplateResponse(request, "admin_logs.html", {"page_title": "Audit Logs"})


@router.get("/admin/theme")
def admin_theme_page(request: Request):
    return templates.TemplateResponse(request, "admin_theme.html", {"page_title": "Theme & Branding"})


@router.get("/admin/api-keys")
def admin_api_keys_page(request: Request):
    return templates.TemplateResponse(request, "admin_api_keys.html", {"page_title": "API Keys"})