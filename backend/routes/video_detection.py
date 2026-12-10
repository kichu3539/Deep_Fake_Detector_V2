import json
from pathlib import Path
from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.database import get_db
from backend.models.analysis import Analysis, AnalysisStatus, MediaType
from backend.models.user import User
from backend.routes.image_detection import _serialize_analysis
from backend.schemas.detection import AnalysisResultResponse, VideoJobAcceptedResponse
from backend.security.authorization import get_current_user
from backend.services.detection_service import run_video_detection_job
from backend.services.media_validator import validate_and_store_upload

router = APIRouter(prefix="/api/detect/video", tags=["Video Detection"])


@router.post("", response_model=VideoJobAcceptedResponse, status_code=status.HTTP_202_ACCEPTED)
async def detect_video(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    validated = await validate_and_store_upload(file, user_id=current_user.id, media_type="video")

    analysis = Analysis(
        user_id=current_user.id,
        media_type=MediaType.VIDEO,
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
    background_tasks.add_task(run_video_detection_job, analysis.id, ip)

    return VideoJobAcceptedResponse(
        analysis_id=analysis.id,
        status=analysis.status.value,
        message="Video uploaded and queued for frame-level forensic analysis.",
        poll_url=f"/api/detect/video/{analysis.id}",
        frames_url=f"/api/detect/video/{analysis.id}/frames",
    )


@router.get("/{analysis_id}", response_model=AnalysisResultResponse)
def get_video_analysis(
    analysis_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    record = (
        db.query(Analysis)
        .filter(Analysis.id == analysis_id, Analysis.user_id == current_user.id, Analysis.media_type == MediaType.VIDEO)
        .first()
    )
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video analysis not found.")
    return _serialize_analysis(record)


@router.get("/{analysis_id}/frames")
def get_video_frames(
    analysis_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    record = (
        db.query(Analysis)
        .filter(Analysis.id == analysis_id, Analysis.user_id == current_user.id, Analysis.media_type == MediaType.VIDEO)
        .first()
    )
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video analysis not found.")

    vis = json.loads(record.visualizations_json) if record.visualizations_json else {}
    return {
        "analysis_id": record.id,
        "status": record.status.value,
        "sampling_strategy": vis.get("sampling_strategy", {}),
        "suspicious_timestamps": vis.get("suspicious_timestamps", []),
        "temporal_anomalies": vis.get("temporal_anomalies", []),
        "frames": vis.get("frames", []),
    }


@router.get("/{analysis_id}/frame/{frame_index}")
def get_video_frame_thumbnail(
    analysis_id: str,
    frame_index: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if frame_index < 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid frame index.")

    record = (
        db.query(Analysis)
        .filter(Analysis.id == analysis_id, Analysis.user_id == current_user.id, Analysis.media_type == MediaType.VIDEO)
        .first()
    )
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video analysis not found.")

    thumb = get_settings().processed_dir / record.id / "frames" / f"frame_{frame_index}.jpg"
    if not thumb.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Frame thumbnail not found.")
    return FileResponse(path=str(thumb), media_type="image/jpeg")