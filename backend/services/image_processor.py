import io
from dataclasses import dataclass, field
from pathlib import Path
import cv2
import numpy as np
from PIL import Image


@dataclass
class ImageForensicData:
    rgb_image: np.ndarray
    width: int
    height: int
    face_boxes: list[dict] = field(default_factory=list)
    face_crops: list[np.ndarray] = field(default_factory=list)
    forensic_signals: list[dict] = field(default_factory=list)
    visualizations: dict = field(default_factory=dict)


def _get_face_cascade():
    cascade_cls = getattr(cv2, "CascadeClassifier", None)
    if cascade_cls is None and hasattr(cv2, "xobjdetect"):
        cascade_cls = getattr(cv2.xobjdetect, "CascadeClassifier", None)
    if cascade_cls is None or not hasattr(cv2, "data"):
        return None
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cascade_cls(cascade_path)
    return None if cascade.empty() else cascade


def detect_faces(rgb_image: np.ndarray) -> tuple[list[dict], list[np.ndarray]]:
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    cascade = _get_face_cascade()
    if cascade is None:
        return [], []

    detections = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    boxes: list[dict] = []
    crops: list[np.ndarray] = []
    h_img, w_img = rgb_image.shape[:2]

    for idx, (x, y, w, h) in enumerate(detections):
        x, y, w, h = int(x), int(y), int(w), int(h)
        boxes.append({
            "face_index": idx,
            "x": x,
            "y": y,
            "width": w,
            "height": h,
            "norm_x": round(x / max(1, w_img), 4),
            "norm_y": round(y / max(1, h_img), 4),
            "norm_w": round(w / max(1, w_img), 4),
            "norm_h": round(h / max(1, h_img), 4),
        })
        crops.append(rgb_image[y : y + h, x : x + w].copy())

    return boxes, crops


def compute_ela_map(rgb_image: np.ndarray, quality: int = 90) -> tuple[np.ndarray, float, float]:
    """Error Level Analysis: recompresses at fixed JPEG quality and measures residual error."""
    buf = io.BytesIO()
    Image.fromarray(rgb_image).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    recompressed = np.asarray(Image.open(buf).convert("RGB"), dtype=np.int16)
    diff = np.abs(rgb_image.astype(np.int16) - recompressed).astype(np.float32)

    mean_err = float(np.mean(diff))
    std_err = float(np.std(diff))
    max_val = float(np.max(diff))
    scale = 255.0 / max_val if max_val > 1.0 else 1.0
    ela_vis = np.clip(diff * scale, 0, 255).astype(np.uint8)
    ela_gray = cv2.cvtColor(ela_vis, cv2.COLOR_RGB2GRAY)
    ela_heat_bgr = cv2.applyColorMap(ela_gray, cv2.COLORMAP_INFERNO)
    ela_heat_rgb = cv2.cvtColor(ela_heat_bgr, cv2.COLOR_BGR2RGB)
    return ela_heat_rgb, round(mean_err, 3), round(std_err, 3)


def process_image_forensics(
    file_path: Path,
    artifact_dir: Path,
) -> ImageForensicData:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(file_path) as img:
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)

    h, w = rgb.shape[:2]
    face_boxes, face_crops = detect_faces(rgb)
    signals: list[dict] = []

    # 1. Error Level Analysis (compression residual indicator)
    ela_heat, ela_mean, ela_std = compute_ela_map(rgb)
    ela_path = artifact_dir / "ela_heatmap.png"
    Image.fromarray(ela_heat).save(ela_path)

    if ela_std > 6.5:
        signals.append({
            "source": "ela_compression_analysis",
            "category": "compression_inconsistency",
            "severity": "medium",
            "summary": f"Elevated spatial variance in JPEG recompression residuals (std={ela_std}, mean={ela_mean}).",
        })
    else:
        signals.append({
            "source": "ela_compression_analysis",
            "category": "compression_uniformity",
            "severity": "info",
            "summary": f"Recompression residual variance is within typical uniform ranges (std={ela_std}, mean={ela_mean}).",
        })

    # 2. Face-vs-background high-frequency Laplacian noise comparison (only when faces exist)
    annotated = rgb.copy()
    if face_boxes:
        gray_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        global_lap = float(cv2.Laplacian(gray_full, cv2.CV_64F).var())

        for box in face_boxes:
            x, y, bw, bh = box["x"], box["y"], box["width"], box["height"]
            cv2.rectangle(annotated, (x, y), (x + bw, y + bh), (99, 91, 255), 3)
            cv2.putText(
                annotated,
                f"Face #{box['face_index'] + 1}",
                (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (99, 91, 255),
                2,
            )

            face_gray = gray_full[y : y + bh, x : x + bw]
            face_lap = float(cv2.Laplacian(face_gray, cv2.CV_64F).var())
            ratio = face_lap / max(global_lap, 1e-3)
            if ratio < 0.25 or ratio > 4.0:
                signals.append({
                    "source": "face_noise_differential",
                    "category": "texture_or_blending_indicator",
                    "severity": "medium",
                    "summary": (
                        f"Face #{box['face_index'] + 1} shows a notable sharpness/noise variance gap "
                        f"compared to the rest of the frame (ratio={round(ratio, 2)})."
                    ),
                })

    annotated_path = artifact_dir / "annotated_faces.png"
    Image.fromarray(annotated).save(annotated_path)

    visualizations = {
        "ela_heatmap_artifact": "ela_heatmap.png",
        "annotated_faces_artifact": "annotated_faces.png",
        "detected_faces": face_boxes,
        "visualization_notice": (
            "Visualizations depict compression residual maps and detected facial regions; "
            "they are suspicious-region indicators, not definitive proof of manipulation."
        ),
    }

    return ImageForensicData(
        rgb_image=rgb,
        width=w,
        height=h,
        face_boxes=face_boxes,
        face_crops=face_crops,
        forensic_signals=signals,
        visualizations=visualizations,
    )