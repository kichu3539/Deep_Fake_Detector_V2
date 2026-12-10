from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models.analysis import Analysis
from backend.models.detection_model import DetectionModel
from backend.models.theme import ThemeSetting
from backend.models.user import AccountStatus, AuditLog, User
from backend.schemas.admin_models import UserStatusUpdateRequest
from backend.security.authorization import get_current_admin
from backend.security.encryption import write_audit_log

router = APIRouter(prefix="/api/admin", tags=["Admin Governance"])


class ThemeUpdateRequest(BaseModel):
    app_name: str | None = None
    primary_color: str | None = None
    secondary_color: str | None = None
    background_color: str | None = None
    sidebar_color: str | None = None
    button_color: str | None = None
    text_color: str | None = None


@router.get("/users")
def list_registered_users(
    search: str = "",
    admin: User = Depends(get_current_admin),
    db: Session = Depends(get_db),
):
    query = db.query(User)
    if search.strip():
        term = f"%{search.strip().lower()}%"
        query = query.filter((func.lower(User.email).like(term)) | (func.lower(User.full_name).like(term)))

    users = query.order_by(User.created_at.desc()).all()
    counts = dict(db.query(Analysis.user_id, func.count(Analysis.id)).group_by(Analysis.user_id).all())

    return [
        {
            "id": u.id,
            "email": u.email,
            "full_name": u.full_name,
            "role": u.role.value,
            "status": u.status.value,
            "is_verified": u.is_verified,
            "api_access_enabled": u.api_access_enabled,
            "analysis_count": counts.get(u.id, 0),
            "last_login_at": u.last_login_at.isoformat() if u.last_login_at else None,
            "created_at": u.created_at.isoformat(),
        }
        for u in users
    ]


@router.patch("/users/{user_id}")
def update_user_account(
    user_id: str,
    payload: UserStatusUpdateRequest,
    request: Request,
    admin: User = Depends(get_current_admin),
    db: Session = Depends(get_db),
):
    target = db.query(User).filter(User.id == user_id).first()
    if not target:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")

    if payload.status is not None:
        try:
            new_status = AccountStatus(payload.status.lower())
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid account status.") from exc
        if target.id == admin.id and new_status != AccountStatus.ACTIVE:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Cannot deactivate your own admin session.")
        target.status = new_status

    if payload.api_access_enabled is not None:
        target.api_access_enabled = payload.api_access_enabled
    if payload.is_verified is not None:
        target.is_verified = payload.is_verified

    db.commit()
    db.refresh(target)

    write_audit_log(
        db,
        action="admin.user_updated",
        actor_user_id=admin.id,
        actor_role="admin",
        resource_type="user",
        resource_id=target.id,
        ip_address=request.client.host if request.client else "unknown",
        details={"status": target.status.value, "api_access_enabled": target.api_access_enabled},
    )
    return {"message": "User updated.", "id": target.id, "status": target.status.value}


@router.delete("/users/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_user_account(
    user_id: str,
    request: Request,
    admin: User = Depends(get_current_admin),
    db: Session = Depends(get_db),
):
    if user_id == admin.id:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Cannot delete your own administrator account.")

    target = db.query(User).filter(User.id == user_id).first()
    if not target:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")

    db.delete(target)
    db.commit()

    write_audit_log(
        db,
        action="admin.user_deleted",
        actor_user_id=admin.id,
        actor_role="admin",
        resource_type="user",
        resource_id=user_id,
        ip_address=request.client.host if request.client else "unknown",
    )


@router.get("/analytics")
def get_admin_analytics(
    _admin: User = Depends(get_current_admin),
    db: Session = Depends(get_db),
):
    total_users = db.query(func.count(User.id)).scalar() or 0
    total_analyses = db.query(func.count(Analysis.id)).scalar() or 0
    active_models = db.query(func.count(DetectionModel.id)).filter(DetectionModel.is_active.is_(True)).scalar() or 0
    by_class = dict(
        db.query(Analysis.classification, func.count(Analysis.id))
        .filter(Analysis.classification.isnot(None))
        .group_by(Analysis.classification)
        .all()
    )
    return {
        "total_users": total_users,
        "total_analyses": total_analyses,
        "active_models": active_models,
        "classifications": {k.value: v for k, v in by_class.items()},
    }


@router.get("/logs")
def get_audit_logs(
    limit: int = 100,
    _admin: User = Depends(get_current_admin),
    db: Session = Depends(get_db),
):
    rows = db.query(AuditLog).order_by(AuditLog.id.desc()).limit(min(limit, 500)).all()
    results = []
    for r in rows:
        ts = getattr(r, "created_at", None) or getattr(r, "timestamp", None)
        results.append(
            {
                "id": r.id,
                "action": r.action,
                "actor_role": r.actor_role,
                "resource_type": r.resource_type,
                "resource_id": r.resource_id,
                "ip_address": r.ip_address,
                "entry_hash": r.record_hash[:16] + "..." if r.record_hash else None,
                "created_at": ts.isoformat() if ts else None,
            }
        )
    return results


@router.put("/theme")
def update_active_theme(
    payload: ThemeUpdateRequest,
    request: Request,
    admin: User = Depends(get_current_admin),
    db: Session = Depends(get_db),
):
    theme = (
        db.query(ThemeSetting)
        .filter(ThemeSetting.is_published.is_(True))
        .order_by(ThemeSetting.id.desc())
        .first()
    )
    if not theme:
        theme = ThemeSetting(is_published=True)
        db.add(theme)

    for k, v in payload.model_dump(exclude_unset=True).items():
        if hasattr(theme, k):
            setattr(theme, k, v)
    db.commit()
    db.refresh(theme)

    write_audit_log(
        db,
        action="admin.theme_updated",
        actor_user_id=admin.id,
        actor_role="admin",
        resource_type="theme",
        resource_id=str(theme.id),
        ip_address=request.client.host if request.client else "unknown",
    )
    return {"message": "Theme updated successfully."}