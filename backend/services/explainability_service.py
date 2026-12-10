import cv2
import numpy as np
from PIL import Image
from backend.detectors.base_detector import BaseDetector


def _compute_pytorch_gradient_saliency(detector, rgb_image: np.ndarray) -> np.ndarray | None:
    """Computes input-gradient saliency map for differentiable PyTorch TorchScript models."""
    net = getattr(detector, "net", None)
    if net is None:
        return None
    try:
        import torch

        w, h = detector.model.input_width, detector.model.input_height
        arr = cv2.resize(rgb_image, (w, h)).astype(np.float32) / 255.0
        mean = np.array(detector.config.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32)
        std = np.array(detector.config.get("std", [0.229, 0.224, 0.225]), dtype=np.float32)
        arr = (arr - mean) / std
        tensor = torch.from_numpy(np.transpose(arr, (2, 0, 1))[np.newaxis, ...]).requires_grad_(True)

        net.zero_grad()
        out = net(tensor)
        target = out[:, 1].sum() if out.ndim == 2 and out.shape[1] > 1 else out.sum()
        target.backward()

        grads = tensor.grad.detach().abs().squeeze(0).max(dim=0)[0].cpu().numpy()
        grads = cv2.resize(grads, (rgb_image.shape[1], rgb_image.shape[0]), interpolation=cv2.INTER_CUBIC)
        g_min, g_max = float(grads.min()), float(grads.max())
        if g_max - g_min < 1e-8:
            return None
        return (grads - g_min) / (g_max - g_min)
    except Exception:
        return None


def _compute_occlusion_saliency(detector: BaseDetector, rgb_image: np.ndarray, grid: int = 4) -> np.ndarray | None:
    """Model-agnostic perturbation sensitivity map measuring score shifts when grid patches are masked."""
    try:
        baseline = detector.predict_image(rgb_image).ai_score
        h, w = rgb_image.shape[:2]
        heatmap = np.zeros((grid, grid), dtype=np.float32)
        fill_color = np.mean(rgb_image, axis=(0, 1)).astype(np.uint8)

        step_y = max(1, h // grid)
        step_x = max(1, w // grid)

        for gy in range(grid):
            for gx in range(grid):
                y0, y1 = gy * step_y, min(h, (gy + 1) * step_y)
                x0, x1 = gx * step_x, min(w, (gx + 1) * step_x)
                occluded = rgb_image.copy()
                occluded[y0:y1, x0:x1] = fill_color
                score = detector.predict_image(occluded).ai_score
                heatmap[gy, gx] = abs(baseline - score)

        h_min, h_max = float(heatmap.min()), float(heatmap.max())
        if h_max - h_min < 1e-6:
            return None
        norm = (heatmap - h_min) / (h_max - h_min)
        upscaled = cv2.resize(norm, (w, h), interpolation=cv2.INTER_CUBIC)
        return cv2.GaussianBlur(upscaled, (0, 0), sigmaX=max(5.0, w * 0.04))
    except Exception:
        return None


def _iou(box_a: dict, box_b: dict) -> float:
    ax1, ay1 = box_a["x"], box_a["y"]
    ax2, ay2 = ax1 + box_a["width"], ay1 + box_a["height"]
    bx1, by1 = box_b["x"], box_b["y"]
    bx2, by2 = bx1 + box_b["width"], by1 + box_b["height"]

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    union = (box_a["width"] * box_a["height"]) + (box_b["width"] * box_b["height"]) - inter
    return inter / max(1, union)


def generate_explainability_artifacts(
    *,
    rgb_image: np.ndarray,
    face_boxes: list[dict],
    detectors: list[BaseDetector],
    artifact_dir,
) -> dict:
    """
    Produces model-attention heatmap and suspicious-region bounding boxes ONLY when
    compatible with a configured detector that has supports_gradcam=True.
    """
    compatible = [d for d in detectors if getattr(d.model, "supports_gradcam", False)]
    if not compatible:
        return {
            "saliency_supported": False,
            "saliency_method": None,
            "saliency_heatmap_artifact": None,
            "suspicious_regions_artifact": None,
            "suspicious_regions": [],
            "saliency_notice": (
                "No enabled model has Grad-CAM or saliency visualization enabled. "
                "Only compression residual (ELA) and face-detection overlays were generated."
            ),
        }

    primary_det = compatible[0]
    method_label = "pytorch_input_gradient_saliency"
    norm_map = _compute_pytorch_gradient_saliency(primary_det, rgb_image)

    if norm_map is None:
        method_label = "occlusion_sensitivity_map"
        norm_map = _compute_occlusion_saliency(primary_det, rgb_image)

    if norm_map is None:
        return {
            "saliency_supported": False,
            "saliency_method": None,
            "saliency_heatmap_artifact": None,
            "suspicious_regions_artifact": None,
            "suspicious_regions": [],
            "saliency_notice": (
                f"Model '{primary_det.model.name}' produced uniform spatial sensitivity across this image; "
                "no localized attention map was generated."
            ),
        }

    # Render blended heatmap overlay
    heat_u8 = np.clip(norm_map * 255.0, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(rgb_image, 0.55, heat_rgb, 0.45, 0)
    Image.fromarray(blended).save(artifact_dir / "saliency_heatmap.png")

    # Extract peak attention bounding boxes
    mask = (norm_map >= 0.72).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    region_vis = rgb_image.copy()
    regions: list[dict] = []

    for idx, cnt in enumerate(sorted(contours, key=cv2.contourArea, reverse=True)[:5]):
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < 16 or bh < 16:
            continue
        box = {"region_index": idx + 1, "x": int(x), "y": int(y), "width": int(bw), "height": int(bh)}
        overlapping_faces = [f["face_index"] + 1 for f in face_boxes if _iou(box, f) > 0.12]
        if overlapping_faces:
            desc = (
                f"Region #{idx + 1} overlaps detected Face #{overlapping_faces[0]}; "
                f"model attention from {primary_det.model.name} is concentrated here."
            )
        else:
            desc = (
                f"Region #{idx + 1} shows elevated model attention from {primary_det.model.name} "
                "indicating localized texture or boundary sensitivity."
            )
        box["explanation"] = desc
        regions.append(box)

        cv2.rectangle(region_vis, (x, y), (x + bw, y + bh), (239, 68, 68), 3)
        cv2.putText(
            region_vis,
            f"Attention #{idx + 1}",
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (239, 68, 68),
            2,
        )

    Image.fromarray(region_vis).save(artifact_dir / "suspicious_regions.png")

    return {
        "saliency_supported": True,
        "saliency_method": method_label,
        "saliency_model": f"{primary_det.model.name} v{primary_det.model.version}",
        "saliency_heatmap_artifact": "saliency_heatmap.png",
        "suspicious_regions_artifact": "suspicious_regions.png",
        "suspicious_regions": regions,
        "saliency_notice": (
            "Attention heatmaps and bounding boxes highlight regions that influenced the model's score. "
            "They are model attention indicators, not definitive proof of manipulation."
        ),
    }