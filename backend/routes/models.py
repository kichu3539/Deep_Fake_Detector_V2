import json
import time
import uuid
from pathlib import Path
import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.database import get_db
from backend.models.detection_model import DetectionModel, ModelFormat
from backend.models.user import User
from backend.schemas.admin_models import ExternalModelCreateRequest, ModelResponse, ModelUpdateRequest
from backend.security.authorization import get_current_admin
from backend.security.encryption import encrypt_secret, sha256_hex, write_audit_log
from backend.services.model_registry import model_registry

router = APIRouter(prefix="/api/admin/models", tags=["Admin Model Management"])

ALLOWED_MODEL_EXTENSIONS = {
    ".onnx": ModelFormat.ONNX,
    ".pt": ModelFormat.PT,
    ".pth": ModelFormat.PTH,
    ".h5": ModelFormat.H5,
    ".keras": ModelFormat.KERAS,
}


def _serialize_model(m: DetectionModel) -> ModelResponse:
    return ModelResponse(
        id=m.id,
        name=m.name,
        version=m.version,
        model_format=m.model_format.value,
        supported_media_types=m.supported_media_types,
        file_sha256=m.file_sha256,
        input_width=m.input_width,
        input_height=m.input_height,
        preprocessing_config=json.loads(m.preprocessing_config) if m.preprocessing_config else {},
        threshold=m.threshold,
        priority=m.priority,
        is_enabled=m.is_enabled,
        is_active=m.is_active,
        supports_gradcam=m.supports_gradcam,
        is_calibrated=m.is_calibrated,
        api_endpoint=m.api_endpoint,
        api_auth_method=m.api_auth_method,
        has_api_key=bool(m.encrypted_api_key),
        timeout_seconds=m.timeout_seconds,
        retry_count=m.retry_count,
        description=m.description,
        documentation=m.documentation,
        limitations=m.limitations,
        dataset_info=m.dataset_info,
        metrics=json.loads(m.metrics_json) if m.metrics_json else {},
        avg_latency_ms=m.avg_latency_ms,
        created_at=m.created_at,
        updated_at=m.updated_at,
    )


def _validate_uploaded_model_bytes(ext: str, raw_bytes: bytes) -> None:
    if not raw_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded model file is empty.")
    if ext == ".onnx":
        try:
            import onnx
            proto = onnx.load_from_string(raw_bytes)
            onnx.checker.check_model(proto)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid ONNX graph structure: {exc}",
            ) from exc


@router.get("", response_model=list[ModelResponse])
def list_models(
    _admin: User = Depends(get_current_admin),
    db: Session = Depends(get_db),
):
    rows = (
        db.query(DetectionModel)
        .order_by(DetectionModel.is_active.desc(), DetectionModel.priority.asc(), DetectionModel.created_at.desc())
        .all()
    )
    return [_serialize_model(m) for m in rows]


@router.post("/upload", response_model=ModelResponse, status_code=status.HTTP_201_CREATED)
async def upload_local_model(
    request: Request,
    file: UploadFile = File(...),
    name: str = Form(...),
    version: str = Form(...),
    supported_media_types: str = Form("image"),
    input_width: int = Form(224),
    input_height: int = Form(224),
    threshold: float = Form(0.5),
    priority: int = Form(100),
    supports_gradcam: bool = Form(False),
    is_calibrated: bool = Form(False),
    preprocessing_config: str = Form("{}"),
    description: str = Form(""),
    documentation: str = Form(""),
    limitations: str = Form(""),
    dataset_info: str = Form(""),
    admin: User = Depends(get_current_admin),
    db: Session = Depends(get_db),
):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_MODEL_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported model extension '{ext}'. Allowed: {', '.join(sorted(ALLOWED_MODEL_EXTENSIONS))}.",
        )

    try:
        parsed_preproc = json.loads(preprocessing_config or "{}")
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="preprocessing_config must be valid JSON.") from exc

    raw_bytes = await file.read()
    _validate_uploaded_model_bytes(ext, raw_bytes)

    digest = sha256_hex(raw_bytes)
    models_dir = get_settings().models_dir
    dest = models_dir / f"{uuid.uuid4().hex}{ext}"
    dest.write_bytes(raw_bytes)

    record = DetectionModel(
        name=name.strip(),
        version=version.strip(),
        model_format=ALLOWED_MODEL_EXTENSIONS[ext],
        supported_media_types=supported_media_types.strip(),
        file_path=str(dest),
        file_sha256=digest,
        input_width=input_width,
        input_height=input_height,
        preprocessing_config=json.dumps(parsed_preproc),
        threshold=threshold,
        priority=priority,
        is_enabled=False,
        is_active=False,
        supports_gradcam=supports_gradcam,
        is_calibrated=is_calibrated,
        description=description or None,
        documentation=documentation or None,
        limitations=limitations or None,
        dataset_info=dataset_info or None,
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    write_audit_log(
        db,
        action="admin.model_uploaded",
        actor_user_id=admin.id,
        actor_role="admin",
        resource_type="detection_model",
        resource_id=record.id,
        ip_address=request.client.host if request.client else "unknown",
        details={"name": record.name, "version": record.version, "sha256": digest},
    )
    return _serialize_model(record)


@router.post("/external", response_model=ModelResponse, status_code=status.HTTP_201_CREATED)
def register_external_model(
    payload: ExternalModelCreateRequest,
    request: Request,
    admin: User = Depends(get_current_admin),
    db: Session = Depends(get_db),
):
    encrypted_key = encrypt_secret(payload.api_key) if payload.api_key else None
    record = DetectionModel(
        name=payload.name.strip(),
        version=payload.version.strip(),
        model_format=ModelFormat.EXTERNAL_API,
        supported_media_types=payload.supported_media_types.strip(),
        api_endpoint=payload.api_endpoint.strip(),
        api_auth_method=payload.api_auth_method.lower(),
        encrypted_api_key=encrypted_key,
        request_format_json=json.dumps(payload.request_format),
        response_mapping_json=json.dumps(payload.response_mapping),
        timeout_seconds=payload.timeout_seconds,
        retry_count=payload.retry_count,
        threshold=payload.threshold,
        priority=payload.priority,
        is_enabled=False,
        is_active=False,
        is_calibrated=payload.is_calibrated,
        description=payload.description,
        documentation=payload.documentation,
        limitations=payload.limitations,
        dataset_info=payload.dataset_info,
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    write_audit_log(
        db,
        action="admin.external_model_registered",
        actor_user_id=admin.id,
        actor_role="admin",
        resource_type="detection_model",
        resource_id=record.id,
        ip_address=request.client.host if request.client else "unknown",
        details={"name": record.name, "version": record.version, "endpoint": record.api_endpoint},
    )
    return _serialize_model(record)


@router.put("/{model_id}", response_model=ModelResponse)
def update_model(
    model_id: str,
    payload: ModelUpdateRequest,
    request: Request,
    admin: User = Depends(get_current_admin),
    db: Session = Depends(get_db),
):
    record = db.query(DetectionModel).filter(DetectionModel.id == model_id).first()
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Detection model not found.")

    updates = payload.model_dump(exclude_unset=True)
    if "api_key" in updates:
        raw_key = updates.pop("api_key")
        record.encrypted_api_key = encrypt_secret(raw_key) if raw_key else None
    if "preprocessing_config" in updates:
        record.preprocessing_config = json.dumps(updates.pop("preprocessing_config"))
    if "request_format" in updates:
        record.request_format_json = json.dumps(updates.pop("request_format"))
    if "response_mapping" in updates:
        record.response_mapping_json = json.dumps(updates.pop("response_mapping"))
    if "metrics" in updates:
        record.metrics_json = json.dumps(updates.pop("metrics"))

    for key, val in updates.items():
        setattr(record, key, val)

    db.commit()
    db.refresh(record)
    model_registry.clear_cache()

    write_audit_log(
        db,
        action="admin.model_updated",
        actor_user_id=admin.id,
        actor_role="admin",
        resource_type="detection_model",
        resource_id=record.id,
        ip_address=request.client.host if request.client else "unknown",
    )
    return _serialize_model(record)


@router.post("/{model_id}/activate", response_model=ModelResponse)
def activate_model(
    model_id: str,
    request: Request,
    admin: User = Depends(get_current_admin),
    db: Session = Depends(get_db),
):
    record = db.query(DetectionModel).filter(DetectionModel.id == model_id).first()
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Detection model not found.")

    # Run compatibility & integrity check BEFORE activation
    try:
        detector = model_registry.instantiate(record)
        if record.model_format != ModelFormat.EXTERNAL_API:
            dummy = np.zeros((record.input_height, record.input_width, 3), dtype=np.uint8)
            _ = detector.predict_image(dummy)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Model failed pre-activation compatibility check: {exc}",
        ) from exc

    record.is_enabled = True
    record.is_active = True
    db.commit()
    db.refresh(record)

    write_audit_log(
        db,
        action="admin.model_activated",
        actor_user_id=admin.id,
        actor_role="admin",
        resource_type="detection_model",
        resource_id=record.id,
        ip_address=request.client.host if request.client else "unknown",
        details={"name": record.name, "version": record.version},
    )
    return _serialize_model(record)


@router.post("/{model_id}/deactivate", response_model=ModelResponse)
def deactivate_model(
    model_id: str,
    request: Request,
    admin: User = Depends(get_current_admin),
    db: Session = Depends(get_db),
):
    record = db.query(DetectionModel).filter(DetectionModel.id == model_id).first()
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Detection model not found.")

    record.is_enabled = False
    record.is_active = False
    db.commit()
    db.refresh(record)
    model_registry.clear_cache()

    write_audit_log(
        db,
        action="admin.model_deactivated",
        actor_user_id=admin.id,
        actor_role="admin",
        resource_type="detection_model",
        resource_id=record.id,
        ip_address=request.client.host if request.client else "unknown",
    )
    return _serialize_model(record)


@router.post("/{model_id}/rollback", response_model=ModelResponse)
def rollback_to_model_version(
    model_id: str,
    request: Request,
    admin: User = Depends(get_current_admin),
    db: Session = Depends(get_db),
):
    target = db.query(DetectionModel).filter(DetectionModel.id == model_id).first()
    if not target:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Target model version not found.")

    try:
        model_registry.instantiate(target)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Rollback target failed compatibility verification: {exc}",
        ) from exc

    # Deactivate sibling versions sharing the same model family name
    siblings = db.query(DetectionModel).filter(DetectionModel.name == target.name, DetectionModel.id != target.id).all()
    for sib in siblings:
        sib.is_active = False
        sib.is_enabled = False

    target.is_enabled = True
    target.is_active = True
    db.commit()
    db.refresh(target)
    model_registry.clear_cache()

    write_audit_log(
        db,
        action="admin.model_rollback",
        actor_user_id=admin.id,
        actor_role="admin",
        resource_type="detection_model",
        resource_id=target.id,
        ip_address=request.client.host if request.client else "unknown",
        details={"name": target.name, "rolled_back_to_version": target.version},
    )
    return _serialize_model(target)


@router.post("/{model_id}/test")
def test_model(
    model_id: str,
    request: Request,
    admin: User = Depends(get_current_admin),
    db: Session = Depends(get_db),
):
    record = db.query(DetectionModel).filter(DetectionModel.id == model_id).first()
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Detection model not found.")

    try:
        detector = model_registry.instantiate(record)
        rng = np.random.default_rng(seed=42)
        sample_rgb = rng.integers(0, 255, size=(record.input_height, record.input_width, 3), dtype=np.uint8)
        t0 = time.perf_counter()
        pred = detector.predict_image(sample_rgb)
        latency = round((time.perf_counter() - t0) * 1000.0, 2)

        record.avg_latency_ms = latency
        db.commit()

        write_audit_log(
            db,
            action="admin.model_tested",
            actor_user_id=admin.id,
            actor_role="admin",
            resource_type="detection_model",
            resource_id=record.id,
            ip_address=request.client.host if request.client else "unknown",
            details={"latency_ms": latency, "predicted_class": pred.predicted_class},
        )
        return {
            "status": "passed",
            "model_id": record.id,
            "model_name": record.name,
            "version": record.version,
            "latency_ms": latency,
            "test_prediction": {
                "predicted_class": pred.predicted_class,
                "ai_score": pred.ai_score,
                "human_score": pred.human_score,
                "model_confidence": pred.model_confidence,
            },
            "stored_validation_metrics": json.loads(record.metrics_json) if record.metrics_json else {},
        }
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Model test failed: {exc}") from exc


@router.delete("/{model_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_model(
    model_id: str,
    request: Request,
    admin: User = Depends(get_current_admin),
    db: Session = Depends(get_db),
):
    record = db.query(DetectionModel).filter(DetectionModel.id == model_id).first()
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Detection model not found.")

    if record.file_path:
        p = Path(record.file_path)
        if p.exists():
            p.unlink(missing_ok=True)

    db.delete(record)
    db.commit()
    model_registry.clear_cache()

    write_audit_log(
        db,
        action="admin.model_deleted",
        actor_user_id=admin.id,
        actor_role="admin",
        resource_type="detection_model",
        resource_id=model_id,
        ip_address=request.client.host if request.client else "unknown",
    )