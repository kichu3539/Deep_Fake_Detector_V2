import shutil
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.database import get_db
from backend.models.analysis import Analysis, AnalysisStatus, MediaType
from backend.models.user import User
from backend.security.authorization import get_current_user
from backend.security.encryption import write_audit_log
from backend.services.report_service import generate_forensic_pdf_report

router = APIRouter(prefix="/api/history", tags=["User History & Reports"])


@router.get("")
def list_user_history(
    media_type: str | None = None,
    limit: int = 50,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    q = db.query(Analysis).filter(Analysis.user_id == current_user.id)
    if media_type and media_type.lower() in ("image", "video"):
        q = q.filter(Analysis.media_type == MediaType(media_type.lower()))

    rows = q.order_by(Analysis.created_at.desc()).limit(min(limit, 200)).all()
    return [
        {
            "id": r.id,
            "media_type": r.media_type.value,
            "original_filename": r.original_filename,
            "status": r.status.value,
            "classification": r.classification.value if r.classification else None,
            "risk_level": r.risk_level,
            "ai_score": r.ai_score,
            "primary_model_name": r.primary_model_name,
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]


@router.get("/{analysis_id}/report")
def download_pdf_report(
    analysis_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    record = (
        db.query(Analysis)
        .filter(Analysis.id == analysis_id, Analysis.user_id == current_user.id)
        .first()
    )
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis not found.")
    if record.status != AnalysisStatus.COMPLETED:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Report is only available for completed analyses.")

    pdf_path = generate_forensic_pdf_report(record)
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=f"VeriLens_Report_{record.id[:8]}.pdf",
    )


@router.delete("/{analysis_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_analysis_record(
    analysis_id: str,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    record = (
        db.query(Analysis)
        .filter(Analysis.id == analysis_id, Analysis.user_id == current_user.id)
        .first()
    )
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis not found.")

    settings = get_settings()
    if record.stored_path:
        Path(record.stored_path).unlink(missing_ok=True)
    shutil.rmtree(settings.processed_dir / record.id, ignore_errors=True)
    (settings.reports_dir / f"report_{record.id}.pdf").unlink(missing_ok=True)

    db.delete(record)
    db.commit()

    write_audit_log(
        db,
        action="analysis.deleted_by_user",
        actor_user_id=current_user.id,
        actor_role="user",
        resource_type="analysis",
        resource_id=analysis_id,
        ip_address=request.client.host if request.client else "unknown",
    )