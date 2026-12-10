import json
import time
import cv2
import numpy as np
from backend.detectors.base_detector import BaseDetector, DetectorPrediction, clamp01, sigmoid, softmax
from backend.models.analysis import DetectionClass


class KerasDetector(BaseDetector):
    def __init__(self, model_record):
        super().__init__(model_record)
        self.keras_model = None
        self.config: dict = json.loads(model_record.preprocessing_config or "{}")

    def load(self) -> None:
        try:
            import tensorflow as tf
        except ImportError as exc:
            raise RuntimeError("TensorFlow is not installed in this environment.") from exc

        if not self.model.file_path:
            raise ValueError("Keras/TensorFlow model file_path is missing.")

        load_kwargs = {"compile": False}
        if self.model.file_path.endswith(".keras"):
            load_kwargs["safe_mode"] = True
        self.keras_model = tf.keras.models.load_model(self.model.file_path, **load_kwargs)
        self._loaded = True

    def predict_image(self, rgb_image: np.ndarray, face_crops: list[np.ndarray] | None = None) -> DetectorPrediction:
        if not self._loaded or self.keras_model is None:
            self.load()

        target = face_crops[0] if (self.config.get("prefer_face_crop") and face_crops) else rgb_image
        t0 = time.perf_counter()
        arr = cv2.resize(target, (self.model.input_width, self.model.input_height)).astype(np.float32) / 255.0
        batch = np.expand_dims(arr, axis=0)
        preds = np.asarray(self.keras_model.predict(batch, verbose=0), dtype=np.float32).reshape(-1)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if preds.size == 1:
            ai_score = clamp01(float(preds[0]) if 0.0 <= preds[0] <= 1.0 else sigmoid(float(preds[0])))
            human_score = clamp01(1.0 - ai_score)
            confidence = clamp01(abs(ai_score - 0.5) * 2.0)
        else:
            probs = preds if np.isclose(np.sum(preds), 1.0, atol=1e-2) else softmax(preds)
            ai_score = clamp01(float(probs[1]))
            human_score = clamp01(float(probs[0]))
            confidence = clamp01(abs(ai_score - human_score))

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
            raw_output={"outputs": [round(float(x), 5) for x in preds[:10]]},
        )