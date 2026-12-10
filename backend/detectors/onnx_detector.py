import json
import time
import cv2
import numpy as np
import onnxruntime as ort
from backend.detectors.base_detector import BaseDetector, DetectorPrediction, clamp01, sigmoid, softmax
from backend.models.analysis import DetectionClass


class ONNXDetector(BaseDetector):
    def __init__(self, model_record):
        super().__init__(model_record)
        self.session: ort.InferenceSession | None = None
        self.input_name: str = ""
        self.input_shape: list = []
        self.config: dict = json.loads(model_record.preprocessing_config or "{}")

    def load(self) -> None:
        if not self.model.file_path:
            raise ValueError("ONNX model file_path is missing.")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            self.model.file_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_shape = list(inp.shape)
        self._loaded = True

    def _preprocess(self, rgb_image: np.ndarray) -> np.ndarray:
        w, h = self.model.input_width, self.model.input_height
        resized = cv2.resize(rgb_image, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)

        scale = float(self.config.get("scale", 1.0 / 255.0))
        resized = resized * scale

        mean = self.config.get("mean", [0.485, 0.456, 0.406])
        std = self.config.get("std", [0.229, 0.224, 0.225])
        if self.config.get("normalize", True):
            resized = (resized - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)

        layout = self.config.get("layout", "NCHW").upper()
        if layout == "NCHW":
            tensor = np.transpose(resized, (2, 0, 1))[np.newaxis, ...]
        else:
            tensor = resized[np.newaxis, ...]
        return np.ascontiguousarray(tensor, dtype=np.float32)

    def _interpret_logits(self, raw: np.ndarray) -> tuple[float, float, float, str, float]:
        flat = np.asarray(raw, dtype=np.float32).reshape(-1)
        class_map: dict[str, int] = self.config.get("class_map", {})

        if flat.size == 1:
            ai_score = clamp01(flat[0] if 0.0 <= flat[0] <= 1.0 and self.config.get("already_probabilities") else sigmoid(float(flat[0])))
            human_score = clamp01(1.0 - ai_score)
            manipulation_score = ai_score if self.config.get("task") == "face_swap" else 0.0
            confidence = abs(ai_score - 0.5) * 2.0
        else:
            probs = flat if self.config.get("already_probabilities") else softmax(flat)
            ai_idx = int(class_map.get("ai_generated", 1 if probs.size > 1 else 0))
            human_idx = int(class_map.get("human_origin", 0))
            manip_idx = class_map.get("face_swapped", class_map.get("ai_edited"))

            ai_score = clamp01(float(probs[ai_idx])) if ai_idx < probs.size else 0.0
            human_score = clamp01(float(probs[human_idx])) if human_idx < probs.size else clamp01(1.0 - ai_score)
            manipulation_score = clamp01(float(probs[int(manip_idx)])) if manip_idx is not None and int(manip_idx) < probs.size else 0.0
            sorted_p = np.sort(probs)
            confidence = clamp01(float(sorted_p[-1] - sorted_p[-2])) if probs.size >= 2 else clamp01(float(sorted_p[-1]))

        threshold = float(self.model.threshold)
        task = self.config.get("task", "ai_detection")
        if task == "face_swap" and manipulation_score >= threshold:
            pred_class = DetectionClass.FACE_SWAPPED.value
        elif task == "ai_edit" and manipulation_score >= threshold:
            pred_class = DetectionClass.AI_EDITED.value
        elif ai_score >= threshold:
            pred_class = DetectionClass.AI_GENERATED.value
        elif human_score >= threshold and confidence >= 0.35:
            pred_class = DetectionClass.HUMAN_ORIGIN.value
        elif max(ai_score, manipulation_score) >= threshold * 0.7:
            pred_class = DetectionClass.SUSPICIOUS.value
        else:
            pred_class = DetectionClass.INCONCLUSIVE.value

        return ai_score, human_score, manipulation_score, pred_class, confidence

    def predict_image(self, rgb_image: np.ndarray, face_crops: list[np.ndarray] | None = None) -> DetectorPrediction:
        if not self._loaded or self.session is None:
            self.load()

        target = face_crops[0] if (self.config.get("prefer_face_crop") and face_crops) else rgb_image
        t0 = time.perf_counter()
        tensor = self._preprocess(target)
        outputs = self.session.run(None, {self.input_name: tensor})
        latency_ms = (time.perf_counter() - t0) * 1000.0

        ai_score, human_score, manip_score, pred_class, confidence = self._interpret_logits(outputs[0])
        return DetectorPrediction(
            model_id=self.model.id,
            model_name=self.model.name,
            model_version=self.model.version,
            ai_score=round(ai_score, 4),
            human_score=round(human_score, 4),
            manipulation_score=round(manip_score, 4),
            model_confidence=round(confidence, 4),
            predicted_class=pred_class,
            is_calibrated=bool(self.model.is_calibrated),
            latency_ms=round(latency_ms, 2),
            supports_gradcam=bool(self.model.supports_gradcam),
            supported_signals=self.config.get("supported_signals", ["model_inference_score"]),
            raw_output={"logits": [round(float(x), 5) for x in np.asarray(outputs[0]).reshape(-1)[:10]]},
        )