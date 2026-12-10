import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from backend.detectors.base_detector import BaseDetector
from backend.services.image_processor import detect_faces


def analyze_video_frames(
    file_path: Path,
    artifact_dir: Path,
    detectors: list[BaseDetector],
    *,
    sample_fps: float = 1.0,
    max_frames: int = 30,
    timeout_seconds: int = 180,
) -> dict:
    frames_dir = artifact_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(file_path))
    if not cap.isOpened():
        raise ValueError("Unable to decode video stream.")

    t_start = time.monotonic()
    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if native_fps <= 0.0:
            native_fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, int(round(native_fps / max(0.1, sample_fps))))

        frame_results: list[dict] = []
        prev_hist: np.ndarray | None = None
        prev_ai_score: float | None = None
        suspicious_timestamps: list[dict] = []
        temporal_anomalies: list[dict] = []

        frame_idx = 0
        sampled_count = 0

        while sampled_count < max_frames:
            if (time.monotonic() - t_start) > timeout_seconds:
                raise TimeoutError(f"Video processing exceeded the {timeout_seconds}s timeout limit.")

            ok, bgr = cap.read()
            if not ok:
                break

            if frame_idx % step != 0:
                frame_idx += 1
                continue

            timestamp_sec = round(frame_idx / native_fps, 2)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            face_boxes, face_crops = detect_faces(rgb)

            # Histogram transition check for abrupt scene / splice changes
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            hist_corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL)) if prev_hist is not None else 1.0
            prev_hist = hist

            per_model_outputs: list[dict] = []
            ai_scores: list[float] = []
            manip_scores: list[float] = []
            confidences: list[float] = []

            for det in detectors:
                pred = det.predict_image(rgb, face_crops=face_crops)
                per_model_outputs.append({
                    "model_name": pred.model_name,
                    "model_version": pred.model_version,
                    "ai_score": pred.ai_score,
                    "human_score": pred.human_score,
                    "manipulation_score": pred.manipulation_score,
                    "confidence": pred.model_confidence,
                    "predicted_class": pred.predicted_class,
                })
                ai_scores.append(pred.ai_score)
                manip_scores.append(pred.manipulation_score)
                confidences.append(pred.model_confidence)

            frame_ai = round(float(np.mean(ai_scores)), 4) if ai_scores else None
            frame_manip = round(float(np.mean(manip_scores)), 4) if manip_scores else None
            frame_conf = round(float(np.mean(confidences)), 4) if confidences else None

            score_jump = abs(frame_ai - prev_ai_score) if (frame_ai is not None and prev_ai_score is not None) else 0.0
            prev_ai_score = frame_ai

            is_suspicious = False
            reasons: list[str] = []
            if frame_ai is not None and frame_ai >= 0.65:
                is_suspicious = True
                reasons.append(f"Elevated frame AI score ({round(frame_ai * 100, 1)}%)")
            if frame_manip is not None and frame_manip >= 0.65:
                is_suspicious = True
                reasons.append(f"Elevated manipulation score ({round(frame_manip * 100, 1)}%)")
            if score_jump >= 0.35:
                is_suspicious = True
                reasons.append(f"Sudden frame-to-frame score shift (+-{round(score_jump * 100, 1)}%)")
                temporal_anomalies.append({
                    "timestamp_sec": timestamp_sec,
                    "frame_index": frame_idx,
                    "type": "temporal_score_jump",
                    "detail": f"Model score jumped by {round(score_jump * 100, 1)}% compared to previous sampled frame.",
                })
            if hist_corr < 0.45:
                temporal_anomalies.append({
                    "timestamp_sec": timestamp_sec,
                    "frame_index": frame_idx,
                    "type": "abrupt_visual_transition",
                    "detail": f"Low histogram correlation ({round(hist_corr, 3)}) indicating abrupt visual transition.",
                })

            # Save compact JPEG thumbnail for timeline / contact sheet
            thumb_name = f"frame_{frame_idx}.jpg"
            thumb_img = Image.fromarray(rgb)
            thumb_img.thumbnail((480, 270))
            thumb_img.save(frames_dir / thumb_name, format="JPEG", quality=82)

            entry = {
                "sample_index": sampled_count,
                "frame_index": frame_idx,
                "timestamp_sec": timestamp_sec,
                "faces_detected": len(face_boxes),
                "ai_score": frame_ai,
                "manipulation_score": frame_manip,
                "model_confidence": frame_conf,
                "histogram_correlation": round(hist_corr, 4),
                "is_suspicious": is_suspicious,
                "reasons": reasons,
                "thumbnail_artifact": thumb_name,
                "model_outputs": per_model_outputs,
            }
            frame_results.append(entry)

            if is_suspicious:
                suspicious_timestamps.append({
                    "frame_index": frame_idx,
                    "timestamp_sec": timestamp_sec,
                    "ai_score": frame_ai,
                    "reasons": reasons,
                    "thumbnail_artifact": thumb_name,
                })

            sampled_count += 1
            frame_idx += 1

        return {
            "sampling_strategy": {
                "target_sample_fps": sample_fps,
                "native_fps": round(native_fps, 3),
                "frame_step": step,
                "total_frames_reported": total_frames,
                "sampled_frame_count": sampled_count,
                "coverage_notice": (
                    f"Only {sampled_count} sampled frames (every {step} frame(s)) were analyzed rather than every "
                    "frame in the video stream. Short manipulations between sampled timestamps may not appear."
                ),
            },
            "frames": frame_results,
            "suspicious_timestamps": suspicious_timestamps,
            "temporal_anomalies": temporal_anomalies,
        }
    finally:
        cap.release()