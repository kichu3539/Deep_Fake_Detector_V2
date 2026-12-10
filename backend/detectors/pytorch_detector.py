import json
import time
import cv2
import numpy as np
from backend.detectors.base_detector import BaseDetector, DetectorPrediction, clamp01, sigmoid, softmax
from backend.models.analysis import DetectionClass


class PyTorchDetector(BaseDetector):
    def __init__(self, model_record):
        super().__init__(model_record)
        self.net = None
        self.hf_pipeline = None
        self.config: dict = json.loads(model_record.preprocessing_config or "{}")

    def load(self) -> None:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch is not installed in this environment.") from exc

        hf_repo = self.config.get("hf_model_id")
        if hf_repo:
            try:
                from transformers import pipeline
            except ImportError as exc:
                raise RuntimeError("transformers package is required for Hugging Face models.") from exc
            self.hf_pipeline = pipeline("image-classification", model=hf_repo, device=-1)
            self._loaded = True
            return

        if not self.model.file_path:
            raise ValueError("PyTorch model file_path is missing.")

        # Prefer TorchScript archive; never call torch.load(..., weights_only=False) on untrusted uploads.
        try:
            self.net = torch.jit.load(self.model.file_path, map_location="cpu")
            self.net.eval()
        except RuntimeError as exc:
            # Verify weights_only=True succeeds as a safe state dict check, but require explicit architecture or TorchScript
            try:
                _ = torch.load(self.model.file_path, map_location="cpu", weights_only=True)
            except Exception as inner_exc:
                raise ValueError(
                    "Model file rejected by safe loader. Export as TorchScript (.pt) or ONNX (.onnx) to prevent arbitrary code execution."
                ) from inner_exc
            raise ValueError(
                "Raw state_dict detected without architecture definition. Export as TorchScript (.pt) or ONNX (.onnx)."
            ) from exc

        self._loaded = True

    def predict_image(self, rgb_image: np.ndarray, face_crops: list[np.ndarray] | None = None) -> DetectorPrediction:
        if not self._loaded:
            self.load()

        target = face_crops[0] if (self.config.get("prefer_face_crop") and face_crops) else rgb_image
        t0 = time.perf_counter()

        if self.hf_pipeline is not None:
            from PIL import Image
            results = self.hf_pipeline(Image.fromarray(target))
            latency_ms = (time.perf_counter() - t0) * 1000.0
            scores = {r["label"].lower(): float(r["score"]) for r in results}
            ai_score = clamp01(max(scores.get("artificial", 0.0), scores.get("fake", 0.0), scores.get("ai", 0.0), scores.get("deepfake", 0.0)))
            human_score = clamp01(max(scores.get("human", 0.0), scores.get("real", 0.0), 1.0 - ai_score))
            confidence = clamp01(abs(ai_score - human_score))
            raw_out = {"labels": results[:5]}
        else:
            import torch
            w, h = self.model.input_width, self.model.input_height
            arr = cv2.resize(target, (w, h)).astype(np.float32) / 255.0
            mean = np.array(self.config.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32)
            std = np.array(self.config.get("std", [0.229, 0.224, 0.225]), dtype=np.float32)
            arr = (arr - mean) / std
            tensor = torch.from_numpy(np.transpose(arr, (2, 0, 1))[np.newaxis, ...])
            with torch.no_grad():
                out = self.net(tensor).cpu().numpy().reshape(-1)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if out.size == 1:
                ai_score = clamp01(sigmoid(float(out[0])))
                human_score = clamp01(1.0 - ai_score)
                confidence = clamp01(abs(ai_score - 0.5) * 2.0)
            else:
                probs = softmax(out)
                ai_score = clamp01(float(probs[1]))
                human_score = clamp01(float(probs[0]))
                confidence = clamp01(abs(ai_score - human_score))
            raw_out = {"logits": [round(float(x), 5) for x in out[:10]]}

        threshold = float(self.model.threshold)
        if ai_score >= threshold:
            pred_class = DetectionClass.AI_GENERATED.value
        elif human_score >= threshold and confidence >= 0.35:
            pred_class = DetectionClass.HUMAN_ORIGIN.value
        else:
            pred_class = DetectionClass.INCONCLUSIVE.value

        return DetectorPrediction(
            model_id=self.model.id,
            model_name=self.model.name,
            model_version=self.model.version,
            ai_score=round(ai_score, 4),
            human_score=round(human_score, 4),
            manipulation_score=0.0,
            model_confidence=round(confidence, 4),
            predicted_class=pred_class,
            is_calibrated=bool(self.model.is_calibrated),
            latency_ms=round(latency_ms, 2),
            supports_gradcam=bool(self.model.supports_gradcam),
            supported_signals=self.config.get("supported_signals", ["model_inference_score"]),
            raw_output=raw_out,
        )