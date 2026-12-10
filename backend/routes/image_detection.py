import json
from pathlib import Path
from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.database import get_db
from backend.models.analysis import Analysis, AnalysisStatus, MediaType
from backend.models.user import User
from backend.schemas.detection import AnalysisResultResponse
from backend.security.authorization import get_current_user
from backend.services.detection_service import run_image_detection_pipeline
from backend.services.media_validator import validate_and_store_upload

router = APIRouter(prefix="/api/detect/image", tags=["Image Detection"])

ALLOWED_ARTIFACTS = {
    "original",
    "ela_heatmap.png",
    "annotated_faces.png",
    "saliency_heatmap.png",
    "suspicious_regions.png",
}


def _serialize_analysis(record: Analysis) -> AnalysisResultResponse:
    return AnalysisResultResponse(
        id=record.id,
        media_type=record.media_type.value,
        status=record.status.value,
        original_filename=record.original_filename,
        mime_type=record.mime_type,
        file_size_bytes=record.file_size_bytes,
        file_sha256=record.file_sha256,
        classification=record.classification.value if record.classification else None,
        ai_score=record.ai_score,
        human_score=record.human_score,
        manipulation_score=record.manipulation_score,
        model_confidence=record.model_confidence,
        risk_level=record.risk_level,
        primary_model_name=record.primary_model_name,
        primary_model_version=record.primary_model_version,
        evidence=json.loads(record.evidence_json) if record.evidence_json else [],
        explanation=record.explanation_text,
        metadata=json.loads(record.metadata_json) if record.metadata_json else {},
        visualizations=json.loads(record.visualizations_json) if record.visualizations_json else {},
        model_outputs=json.loads(record.model_outputs_json) if record.model_outputs_json else [],
        chain_of_custody=json.loads(record.chain_of_custody_json) if record.chain_of_custody_json else {},
        error_message=record.error_message,
        processing_ms=record.processing_ms,
        created_at=record.created_at,
        completed_at=record.completed_at,
    )


@router.post("", response_model=AnalysisResultResponse, status_code=status.HTTP_201_CREATED)
async def detect_image(
    request: Request,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    validated = await validate_and_store_upload(file, user_id=current_user.id, media_type="image")

    analysis = Analysis(
        user_id=current_user.id,
        media_type=MediaType.IMAGE,
        status=AnalysisStatus.QUEUED,
        original_filename=validated.original_filename,
        mime_type=validated.mime_type,
        file_size_bytes=validated.file_size_bytes,
        stored_path=str(validated.stored_path),
        file_sha256=validated.file_sha256,
    )
    db.add(analysis)
    db.commit()
    db.refresh(analysis)

    ip = request.client.host if request.client else "unknown"
    completed = run_image_detection_pipeline(db, analysis=analysis, ip_address=ip)
    return _serialize_analysis(completed)


@router.get("/{analysis_id}", response_model=AnalysisResultResponse)
def get_image_analysis(
    analysis_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    record = (
        db.query(Analysis)
        .filter(Analysis.id == analysis_id, Analysis.user_id == current_user.id, Analysis.media_type == MediaType.IMAGE)
        .first()
    )
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image analysis not found.")
    return _serialize_analysis(record)


@router.get("/{analysis_id}/artifact/{artifact_name}")
def get_image_artifact(
    analysis_id: str,
    artifact_name: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if artifact_name not in ALLOWED_ARTIFACTS:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid artifact requested.")

    record = (
        db.query(Analysis)
        .filter(Analysis.id == analysis_id, Analysis.user_id == current_user.id, Analysis.media_type == MediaType.IMAGE)
        .first()
    )
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis not found.")

    if artifact_name == "original":
        target = Path(record.stored_path)
    else:
        target = get_settings().processed_dir / record.id / artifact_name

    if not target.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Artifact not available.")
    return FileResponse(path=str(target))