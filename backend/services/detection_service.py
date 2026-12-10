import json
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.database import SessionLocal
from backend.detectors.base_detector import DetectorPrediction
from backend.models.analysis import Analysis, AnalysisStatus, DetectionClass
from backend.security.encryption import write_audit_log
from backend.services.explainability_service import generate_explainability_artifacts
from backend.services.image_processor import process_image_forensics
from backend.services.metadata_service import extract_image_metadata, extract_video_metadata
from backend.services.model_registry import model_registry
from backend.services.video_processor import analyze_video_frames

PROBABILISTIC_DISCLAIMER = (
    "Automated media forensics is probabilistic and cannot establish authenticity or origin with absolute certainty. "
    "Uncalibrated model scores represent model output signals rather than scientifically calibrated probabilities."
)

NO_MODEL_MESSAGE = "No compatible detection model is currently configured."


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _aggregate_predictions(
    predictions: list[DetectorPrediction],
    forensic_signals: list[dict],
) -> dict:
    settings = get_settings()

    if not predictions:
        return {
            "classification": DetectionClass.INCONCLUSIVE,
            "ai_score": None,
            "human_score": None,
            "manipulation_score": None,
            "model_confidence": None,
            "risk_level": "Indeterminate",
            "primary_model_name": None,
            "primary_model_version": None,
            "explanation": NO_MODEL_MESSAGE,
            "evidence": [s["summary"] for s in forensic_signals],
            "disagreement_detected": False,
        }

    ai_scores = [p.ai_score for p in predictions]
    human_scores = [p.human_score for p in predictions]
    manip_scores = [p.manipulation_score for p in predictions]
    confidences = [p.model_confidence for p in predictions]

    spread = max(ai_scores) - min(ai_scores) if len(ai_scores) > 1 else 0.0
    all_calibrated = all(p.is_calibrated for p in predictions)
    disagreement = len(predictions) > 1 and spread > settings.MODEL_DISAGREEMENT_THRESHOLD

    primary = predictions[0]
    evidence: list[str] = [s["summary"] for s in forensic_signals]

    if disagreement:
        evidence.append(
            f"Significant disagreement across {len(predictions)} models "
            f"(AI score range: {round(min(ai_scores)*100, 1)}% to {round(max(ai_scores)*100, 1)}%)."
        )
        return {
            "classification": DetectionClass.INCONCLUSIVE,
            "ai_score": None,
            "human_score": None,
            "manipulation_score": None,
            "model_confidence": round(float(min(confidences)), 4),
            "risk_level": "Indeterminate",
            "primary_model_name": primary.model_name,
            "primary_model_version": primary.model_version,
            "explanation": (
                "Enabled detection models produced conflicting assessments beyond the allowed disagreement threshold. "
                "Per forensic safeguards, the outcome is marked Inconclusive rather than forcing a confident label. "
                + PROBABILISTIC_DISCLAIMER
            ),
            "evidence": evidence,
            "disagreement_detected": True,
        }

    agg_ai = round(float(np.mean(ai_scores)), 4)
    agg_human = round(float(np.mean(human_scores)), 4)
    agg_manip = round(float(np.mean(manip_scores)), 4)
    agg_conf = round(float(np.mean(confidences)), 4)

    has_medium_forensic_flag = any(s.get("severity") in ("medium", "high") for s in forensic_signals)

    classes = {p.predicted_class for p in predictions}
    if DetectionClass.FACE_SWAPPED.value in classes and agg_manip >= 0.6:
        final_class = DetectionClass.FACE_SWAPPED
        risk = "High"
    elif DetectionClass.AI_EDITED.value in classes and agg_manip >= 0.6:
        final_class = DetectionClass.AI_EDITED
        risk = "High"
    elif agg_ai >= 0.70:
        final_class = DetectionClass.AI_GENERATED
        risk = "High"
    elif agg_ai >= 0.45 or agg_manip >= 0.45 or (agg_ai < 0.45 and has_medium_forensic_flag and agg_conf < 0.5):
        final_class = DetectionClass.SUSPICIOUS
        risk = "Medium"
    elif agg_human >= 0.65 and agg_conf >= 0.35 and not has_medium_forensic_flag:
        final_class = DetectionClass.HUMAN_ORIGIN
        risk = "Low"
    else:
        final_class = DetectionClass.INCONCLUSIVE
        risk = "Indeterminate"

    calib_note = (
        "Scores reflect validated calibrated model outputs."
        if all_calibrated
        else "Displayed scores are uncalibrated model outputs and not calibrated probabilities."
    )
    explanation = (
        f"Analyzed using {len(predictions)} compatible model(s) led by {primary.model_name} v{primary.model_version}. "
        f"Classification: {final_class.value.replace('_', ' ').title()}. {calib_note} {PROBABILISTIC_DISCLAIMER}"
    )

    return {
        "classification": final_class,
        "ai_score": agg_ai,
        "human_score": agg_human,
        "manipulation_score": agg_manip,
        "model_confidence": agg_conf,
        "risk_level": risk,
        "primary_model_name": primary.model_name,
        "primary_model_version": primary.model_version,
        "explanation": explanation,
        "evidence": evidence,
        "disagreement_detected": False,
    }


def run_image_detection_pipeline(
    db: Session,
    *,
    analysis: Analysis,
    ip_address: str | None = None,
) -> Analysis:
    settings = get_settings()
    t0 = time.perf_counter()
    events = [{"event": "pipeline_started", "timestamp": _utcnow_iso()}]
    analysis.status = AnalysisStatus.PROCESSING
    db.commit()

    try:
        file_path = Path(analysis.stored_path)
        artifact_dir = settings.processed_dir / analysis.id

        metadata = extract_image_metadata(file_path)
        events.append({"event": "metadata_extracted", "timestamp": _utcnow_iso()})

        forensics = process_image_forensics(file_path, artifact_dir)
        events.append({
            "event": "forensic_signals_extracted",
            "faces_detected": len(forensics.face_boxes),
            "timestamp": _utcnow_iso(),
        })

        detectors = model_registry.get_compatible_detectors(db, media_type="image")
        predictions: list[DetectorPrediction] = []
        for det in detectors:
            predictions.append(det.predict_image(forensics.rgb_image, face_crops=forensics.face_crops))

        events.append({
            "event": "model_inference_completed",
            "models_run": [f"{p.model_name}:{p.model_version}" for p in predictions],
            "timestamp": _utcnow_iso(),
        })

        saliency_info = generate_explainability_artifacts(
            rgb_image=forensics.rgb_image,
            face_boxes=forensics.face_boxes,
            detectors=detectors,
            artifact_dir=artifact_dir,
        )
        merged_visualizations = {**forensics.visualizations, **saliency_info}
        for reg in saliency_info.get("suspicious_regions", []):
            forensics.forensic_signals.append({
                "source": saliency_info["saliency_method"],
                "category": "model_attention_region",
                "severity": "info",
                "summary": reg["explanation"],
            })

        agg = _aggregate_predictions(predictions, forensics.forensic_signals)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        analysis.classification = agg["classification"]
        analysis.ai_score = agg["ai_score"]
        analysis.human_score = agg["human_score"]
        analysis.manipulation_score = agg["manipulation_score"]
        analysis.model_confidence = agg["model_confidence"]
        analysis.risk_level = agg["risk_level"]
        analysis.primary_model_name = agg["primary_model_name"]
        analysis.primary_model_version = agg["primary_model_version"]
        analysis.evidence_json = json.dumps(agg["evidence"])
        analysis.explanation_text = agg["explanation"]
        analysis.metadata_json = json.dumps(metadata)
        analysis.visualizations_json = json.dumps(merged_visualizations)
        analysis.model_outputs_json = json.dumps([
            {
                "model_id": p.model_id,
                "model_name": p.model_name,
                "model_version": p.model_version,
                "ai_score": p.ai_score,
                "human_score": p.human_score,
                "manipulation_score": p.manipulation_score,
                "model_confidence": p.model_confidence,
                "predicted_class": p.predicted_class,
                "is_calibrated": p.is_calibrated,
                "latency_ms": p.latency_ms,
                "supported_signals": p.supported_signals,
            }
            for p in predictions
        ])
        analysis.chain_of_custody_json = json.dumps({
            "analysis_id": analysis.id,
            "user_id": analysis.user_id,
            "original_file_sha256": analysis.file_sha256,
            "hash_verification_note": "A matching SHA-256 hash verifies byte-level file identity, not media authenticity.",
            "events": events,
        })
        analysis.processing_ms = elapsed_ms
        analysis.status = AnalysisStatus.COMPLETED
        analysis.completed_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(analysis)

        write_audit_log(
            db,
            action="analysis.image_completed",
            actor_user_id=analysis.user_id,
            actor_role="user",
            resource_type="analysis",
            resource_id=analysis.id,
            ip_address=ip_address,
            details={"classification": analysis.classification.value, "models_count": len(predictions)},
        )
        return analysis
    except Exception as exc:
        analysis.status = AnalysisStatus.FAILED
        analysis.error_message = "Image analysis failed during processing."
        db.commit()
        write_audit_log(
            db,
            action="analysis.image_failed",
            actor_user_id=analysis.user_id,
            resource_type="analysis",
            resource_id=analysis.id,
            ip_address=ip_address,
            details={"error_type": type(exc).__name__},
        )
        raise


def run_video_detection_job(analysis_id: str, ip_address: str | None = None) -> None:
    """Isolated background worker entry point for video analysis."""
    settings = get_settings()
    db = SessionLocal()
    try:
        analysis = db.query(Analysis).filter(Analysis.id == analysis_id).first()
        if not analysis:
            return

        t0 = time.perf_counter()
        events = [{"event": "video_job_started", "timestamp": _utcnow_iso()}]
        analysis.status = AnalysisStatus.PROCESSING
        db.commit()

        file_path = Path(analysis.stored_path)
        artifact_dir = settings.processed_dir / analysis.id
        metadata = extract_video_metadata(file_path)
        events.append({"event": "video_metadata_extracted", "timestamp": _utcnow_iso()})

        detectors = model_registry.get_compatible_detectors(db, media_type="video")
        if not detectors:
            detectors = model_registry.get_compatible_detectors(db, media_type="image")

        video_data = analyze_video_frames(
            file_path,
            artifact_dir,
            detectors,
            sample_fps=settings.VIDEO_FRAME_SAMPLE_FPS,
            max_frames=settings.VIDEO_MAX_SAMPLED_FRAMES,
            timeout_seconds=settings.VIDEO_PROCESSING_TIMEOUT_SECONDS,
        )
        events.append({
            "event": "frames_analyzed",
            "sampled_frames": video_data["sampling_strategy"]["sampled_frame_count"],
            "models_count": len(detectors),
            "timestamp": _utcnow_iso(),
        })

        frames = video_data["frames"]
        evidence = [video_data["sampling_strategy"]["coverage_notice"]]
        for anomaly in video_data["temporal_anomalies"][:10]:
            evidence.append(f"[{anomaly['timestamp_sec']}s] {anomaly['detail']}")

        if not detectors:
            analysis.classification = DetectionClass.INCONCLUSIVE
            analysis.risk_level = "Indeterminate"
            analysis.explanation_text = NO_MODEL_MESSAGE
            analysis.evidence_json = json.dumps(evidence)
        else:
            scored_ai = [f["ai_score"] for f in frames if f["ai_score"] is not None]
            scored_manip = [f["manipulation_score"] for f in frames if f["manipulation_score"] is not None]
            scored_conf = [f["model_confidence"] for f in frames if f["model_confidence"] is not None]

            mean_ai = round(float(np.mean(scored_ai)), 4) if scored_ai else None
            max_ai = round(float(np.max(scored_ai)), 4) if scored_ai else None
            mean_manip = round(float(np.mean(scored_manip)), 4) if scored_manip else 0.0
            mean_conf = round(float(np.mean(scored_conf)), 4) if scored_conf else None

            suspicious_ratio = len(video_data["suspicious_timestamps"]) / max(1, len(frames))
            if mean_ai is None:
                final_class = DetectionClass.INCONCLUSIVE
                risk = "Indeterminate"
            elif mean_manip >= 0.65:
                final_class = DetectionClass.FACE_SWAPPED
                risk = "High"
            elif mean_ai >= 0.70 or (max_ai is not None and max_ai >= 0.85 and suspicious_ratio >= 0.25):
                final_class = DetectionClass.AI_GENERATED
                risk = "High"
            elif mean_ai >= 0.45 or len(video_data["suspicious_timestamps"]) > 0:
                final_class = DetectionClass.SUSPICIOUS
                risk = "Medium"
            elif mean_conf is not None and mean_conf >= 0.35:
                final_class = DetectionClass.HUMAN_ORIGIN
                risk = "Low"
            else:
                final_class = DetectionClass.INCONCLUSIVE
                risk = "Indeterminate"

            analysis.classification = final_class
            analysis.ai_score = mean_ai
            analysis.human_score = round(1.0 - mean_ai, 4) if mean_ai is not None else None
            analysis.manipulation_score = mean_manip
            analysis.model_confidence = mean_conf
            analysis.risk_level = risk
            analysis.primary_model_name = detectors[0].model.name
            analysis.primary_model_version = detectors[0].model.version
            analysis.evidence_json = json.dumps(evidence)
            analysis.explanation_text = (
                f"Evaluated {len(frames)} sampled video frames using {len(detectors)} model(s). "
                f"Flagged {len(video_data['suspicious_timestamps'])} suspicious frame timestamp(s). "
                f"{video_data['sampling_strategy']['coverage_notice']} {PROBABILISTIC_DISCLAIMER}"
            )

        analysis.metadata_json = json.dumps(metadata)
        analysis.visualizations_json = json.dumps(video_data)
        analysis.model_outputs_json = json.dumps([
            {"model_id": d.model.id, "model_name": d.model.name, "model_version": d.model.version}
            for d in detectors
        ])
        analysis.chain_of_custody_json = json.dumps({
            "analysis_id": analysis.id,
            "user_id": analysis.user_id,
            "original_file_sha256": analysis.file_sha256,
            "hash_verification_note": "A matching SHA-256 hash verifies byte-level file identity, not media authenticity.",
            "events": events,
        })
        analysis.processing_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        analysis.status = AnalysisStatus.COMPLETED
        analysis.completed_at = datetime.now(timezone.utc)
        db.commit()

        write_audit_log(
            db,
            action="analysis.video_completed",
            actor_user_id=analysis.user_id,
            actor_role="user",
            resource_type="analysis",
            resource_id=analysis.id,
            ip_address=ip_address,
            details={"sampled_frames": len(frames), "classification": analysis.classification.value},
        )
    except TimeoutError:
        analysis = db.query(Analysis).filter(Analysis.id == analysis_id).first()
        if analysis:
            analysis.status = AnalysisStatus.FAILED
            analysis.error_message = "Video processing timed out before completion."
            db.commit()
    except Exception as exc:
        analysis = db.query(Analysis).filter(Analysis.id == analysis_id).first()
        if analysis:
            analysis.status = AnalysisStatus.FAILED
            analysis.error_message = "Video analysis failed during decoding or inference."
            db.commit()
        write_audit_log(
            db,
            action="analysis.video_failed",
            resource_type="analysis",
            resource_id=analysis_id,
            ip_address=ip_address,
            details={"error_type": type(exc).__name__},
        )
    finally:
        db.close()